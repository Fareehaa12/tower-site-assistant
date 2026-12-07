"""Read-only LangChain tools. Every tool validates its input and returns JSON text with evidence IDs."""
from __future__ import annotations

import json
from typing import Optional

from langchain_core.tools import tool

from . import records, vision
from .knowledge import KnowledgeBase, normalise_model

_KB: KnowledgeBase | None = None
LAST_IMAGES: list[str] = []          # artifacts opened in the current turn (shown by the app)


def set_knowledge_base(kb: KnowledgeBase):
    global _KB
    _KB = kb


def _j(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1)


@tool
def search_knowledge(query: str, equipment_model: Optional[str] = None, warning_code: Optional[str] = None) -> str:
    """Search the approved equipment manual (EM), troubleshooting guide (TG) and safety/escalation SOP (SOP).
    Use for meanings of warning codes, approved observation/escalation procedures, specialist routing,
    prohibited actions and data limitations. Pass equipment_model (NS-200, NS-220, GL-100) and warning_code
    (e.g. A-17) whenever they are known, because codes mean different things on different models."""
    if _KB is None:
        return _j({"error": "knowledge base not initialised"})
    hits = _KB.advanced(query, k=4, equipment_model=equipment_model, warning_code=warning_code)
    return _j({"retrieval": "hybrid BM25+semantic, model filter, rerank",
               "rewritten_query": hits[0].extra.get("rewritten") if hits else query,
               "results": [{"section_id": h.section_id, "chunk_id": h.chunk_id,
                            "source": h.doc.metadata["source"], "text": h.doc.page_content} for h in hits]})


@tool
def analyze_panel_image(image: str) -> str:
    """Read a submitted FIELD panel image (artifact ID like PANEL-001 or its catalogued path such as
    images/panels/panel_001.png). Returns only the visible model label, warning code, measured value and
    indicator. This is a field observation at one moment, not live telemetry."""
    art, path, msg = records.resolve_artifact(image)
    if art is None:
        return _j({"status": "refused", "message": msg})
    if art["category"] != "field_panel":
        return _j({"status": "wrong_tool", "message": f"{art['artifact_id']} is a reference diagram; use get_reference_diagram."})
    LAST_IMAGES.append(art["file_path"])
    obs = vision.read_panel(path)
    return _j({"status": "ok", "artifact_id": art["artifact_id"], "evidence_type": "FIELD OBSERVATION (submitted image)",
               "catalogue_site_id": art["site_id"], "visible": obs,
               "note": "Visible values only; no live conditions can be inferred from a photo."})


@tool
def search_visual_artifacts(query: str, equipment_model: Optional[str] = None, category: Optional[str] = None) -> str:
    """Search the artifact catalogue (reference diagrams DIAG-xxx and field panel captures PANEL-xxx) by
    description, model or tags. category may be 'reference_diagram' or 'field_panel'. Returns IDs and paths."""
    model = normalise_model(equipment_model) if equipment_model else None
    if category not in (None, "reference_diagram", "field_panel"):
        category = None
    return _j({"results": records.search_catalogue(query, model, category)})


@tool
def get_reference_diagram(artifact_id: str) -> str:
    """Fetch an original labelled REFERENCE diagram (DIAG-001 NS-200, DIAG-002 NS-220, DIAG-003 GL-100) and
    describe where each field is. Reference diagrams show layout only, never the condition of a real unit."""
    art, path, msg = records.resolve_artifact(artifact_id)
    if art is None:
        return _j({"status": "refused", "message": msg})
    if art["category"] != "reference_diagram":
        return _j({"status": "wrong_tool", "message": f"{art['artifact_id']} is a field capture; use analyze_panel_image."})
    LAST_IMAGES.append(art["file_path"])
    return _j({"status": "ok", "artifact_id": art["artifact_id"], "evidence_type": "REFERENCE DIAGRAM (not live)",
               "equipment_model": art["equipment_model"], "file_path": art["file_path"],
               "catalogue_description": art["description"], "visual_description": vision.describe_diagram(path)})


@tool
def lookup_site(site_id: str) -> str:
    """Look up a site in the site register (recorded equipment model, region, asset ID). Read-only."""
    return _j(records.site_lookup(site_id))


@tool
def get_incident_history(site_id: str, warning_code: Optional[str] = None, equipment_model: Optional[str] = None) -> str:
    """Find HISTORICAL incidents for an exact site ID, optionally filtered by warning code and model.
    Historical records are not live readings and not the confirmed cause of a new warning."""
    return _j(records.incident_history(site_id, warning_code, equipment_model))


ALL_TOOLS = [search_knowledge, analyze_panel_image, search_visual_artifacts, get_reference_diagram,
             lookup_site, get_incident_history]

CAPABILITY_OF_TOOL = {
    "search_knowledge": "knowledge_search",
    "analyze_panel_image": "image_analysis",
    "search_visual_artifacts": "artifact_retrieval",
    "get_reference_diagram": "artifact_retrieval",
    "lookup_site": "site_lookup",
    "get_incident_history": "site_history",
}
