"""Knowledge base: loading, chunking, basic (semantic) and advanced (hybrid + filter + rerank) retrieval."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from . import config

SECTION_RE = re.compile(r"^([A-Z]{2,3}-\d{2}) \| (.+)$")
MODEL_RE = re.compile(r"\b(NS-?200|NS-?220|GL-?100)\b", re.I)
CODE_RE = re.compile(r"\b([AHP])-?(\d{2})\b", re.I)
MODELS = ["NS-200", "NS-220", "GL-100"]


def normalise_model(text: str | None) -> str | None:
    if not text:
        return None
    m = MODEL_RE.search(text)
    if not m:
        return None
    raw = m.group(1).upper().replace("-", "")
    return f"{raw[:2]}-{raw[2:]}"


def find_codes(text: str) -> list[str]:
    return sorted({f"{a.upper()}-{b}" for a, b in CODE_RE.findall(text or "")})


# ---------------------------------------------------------------- loading / chunking
def load_sections() -> list[Document]:
    """One Document per section, keeping section ID, title, source path and revision."""
    sections = []
    for fname in config.KB_FILES:
        path = config.KB_DIR / fname
        lines = path.read_text(encoding="utf-8").splitlines()
        revision = next((l.split("|")[0].replace("Revision", "").strip() for l in lines if l.startswith("Revision")), "")
        current, body = None, []

        def flush():
            if current:
                sid, title = current
                text = " ".join(body).strip()
                sections.append(Document(
                    page_content=f"{sid} | {title}\n{text}",
                    metadata={"section_id": sid, "title": title, "source": f"knowledge_base/{fname}",
                              "revision": revision}))

        for line in lines:
            m = SECTION_RE.match(line.strip())
            if m:
                flush()
                current, body = (m.group(1), m.group(2)), []
            elif current and line.strip():
                body.append(line.strip())
        flush()
    return sections


def chunk_sections(sections: list[Document], chunk_size: int = 380, overlap: int = 60) -> list[Document]:
    """Split long sections; every chunk keeps the section header, its section ID and a unique chunk ID."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap,
                                              separators=[". ", " "], keep_separator="end")
    chunks = []
    for sec in sections:
        header, body = sec.page_content.split("\n", 1)
        parts = splitter.split_text(body)
        for i, part in enumerate(parts, 1):
            text = f"{header}\n{part.strip()}"
            md = dict(sec.metadata)
            md.update(chunk_id=f"{md['section_id']}#c{i}", chunk_index=i, n_chunks=len(parts),
                      models=[m for m in MODELS if m in text or m in header],
                      codes=find_codes(text),
                      title_models=[m for m in MODELS if m in header], title_codes=find_codes(header))
            chunks.append(Document(page_content=text, metadata=md))
    return chunks


# ---------------------------------------------------------------- retrieval
def _tokens(text: str) -> list[str]:
    # keep identifiers such as ns-200 / a-17 together so BM25 can match them exactly
    return re.findall(r"[a-z]{1,3}-\d{2,3}|[a-z0-9]+", text.lower())


@dataclass
class Hit:
    doc: Document
    score: float
    stage: str
    extra: dict = field(default_factory=dict)

    @property
    def section_id(self):
        return self.doc.metadata["section_id"]

    @property
    def chunk_id(self):
        return self.doc.metadata["chunk_id"]


class KnowledgeBase:
    def __init__(self, embeddings, chunks: list[Document] | None = None, use_reranker: bool = True):
        from langchain_community.vectorstores import FAISS
        self.chunks = chunks or chunk_sections(load_sections())
        self.by_id = {c.metadata["chunk_id"]: c for c in self.chunks}
        self.vectorstore = FAISS.from_documents(self.chunks, embeddings)
        self.bm25 = BM25Okapi([_tokens(c.page_content) for c in self.chunks])
        self.ranker = None
        self.rerank_status = "disabled"
        if use_reranker:
            try:
                from flashrank import Ranker
                self.ranker = Ranker(model_name=config.RERANK_MODEL, cache_dir=str(config.CACHE_DIR / "flashrank"))
                self.rerank_status = f"FlashRank {config.RERANK_MODEL}"
            except Exception as exc:  # weights could not be downloaded -> hybrid order is kept
                self.rerank_status = f"unavailable ({type(exc).__name__}); hybrid order used"

    # --- basic: semantic only
    def semantic(self, query: str, k: int = 5) -> list[Hit]:
        res = self.vectorstore.similarity_search_with_score(query, k=k)
        return [Hit(d, float(s), "semantic") for d, s in res]

    def keyword(self, query: str, k: int = 5) -> list[Hit]:
        scores = self.bm25.get_scores(_tokens(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [Hit(self.chunks[i], float(scores[i]), "bm25") for i in order]

    # --- query transformation
    @staticmethod
    def transform_query(query: str, equipment_model: str | None = None, warning_code: str | None = None) -> dict:
        model = normalise_model(equipment_model) or normalise_model(query)
        codes = find_codes(warning_code or "") or find_codes(query)
        rewritten = query
        extra = [x for x in [model, *codes] if x and x not in query]
        if extra:
            rewritten = f"{query} ({' '.join(extra)})"
        return {"query": rewritten, "model": model, "codes": codes}

    # --- advanced: transform -> BM25 + semantic -> RRF -> model filter -> rerank
    def advanced(self, query: str, k: int = 5, equipment_model: str | None = None,
                 warning_code: str | None = None, pool: int = 15, rrf_k: int = 60) -> list[Hit]:
        t = self.transform_query(query, equipment_model, warning_code)
        sem = self.semantic(t["query"], k=pool)
        kw = self.keyword(t["query"], k=pool)
        fused: dict[str, float] = {}
        for hits in (sem, kw):
            for rank, h in enumerate(hits, 1):
                fused[h.chunk_id] = fused.get(h.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
        cands = sorted(fused, key=lambda cid: -fused[cid])

        # metadata filter: a model-specific chunk about ANOTHER model is dropped when the model is known
        if t["model"]:
            other = [m for m in MODELS if m != t["model"]]
            def wrong_model(cid):
                ms = self.by_id[cid].metadata["models"]
                return bool(ms) and t["model"] not in ms and any(m in ms for m in other)
            cands = [c for c in cands if not wrong_model(c)]

        cands = cands[: max(pool, k)]
        if self.ranker is not None:
            from flashrank import RerankRequest
            passages = [{"id": cid, "text": self.by_id[cid].page_content} for cid in cands]
            ranked = self.ranker.rerank(RerankRequest(query=t["query"], passages=passages))
            order = [(r["id"], float(r["score"])) for r in ranked]
            stage = "hybrid+rerank"
        else:
            order = [(c, fused[c]) for c in cands]
            stage = "hybrid"

        # identifier boost: a section whose TITLE names the asked code (and model) is the primary source for it
        def boost(cid):
            md = self.by_id[cid].metadata
            b = 0
            if t["codes"] and set(t["codes"]) & set(md["title_codes"]):
                b += 2
            if t["model"] and t["model"] in md["title_models"]:
                b += 1
            return b
        order = sorted(order, key=lambda x: -boost(x[0]))          # stable: keeps rerank order within a group
        return [Hit(self.by_id[c], sc, stage, {"rewritten": t["query"], "boost": boost(c)}) for c, sc in order[:k]]


def make_embeddings():
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    return GoogleGenerativeAIEmbeddings(model=config.EMBEDDING_MODEL)
