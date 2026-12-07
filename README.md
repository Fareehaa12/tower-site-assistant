# Tower Site Support Assistant (Module 8, Session 3)

Fareeha Fatima · JazzWorld AI Associate Program · Module 8

A read-only LangChain agent that helps a field engineer understand an equipment warning. It answers using
the approved manuals, the panel photo and the site and incident history, and cites section, chunk, incident
and image IDs. **All sites, codes, records and images are fictional training data.**

![Architecture](architecture.png)

## What it does
| Requirement | Implementation |
|---|---|
| Advanced RAG | Section-aware chunks with `section_id`, `chunk_id` (e.g. `EM-02#c1`), source, revision, models and codes. **Basic** = FAISS semantic search (Gemini embeddings). **Advanced** = query transformation (detect model and code), BM25 and semantic search fused with Reciprocal Rank Fusion, a metadata filter for the wrong equipment model, then FlashRank cross-encoder reranking and an identifier boost (sections whose title names the asked code and model come first). |
| Multimodal | `analyze_panel_image` reads field panel captures with the Gemini vision model and returns visible fields only (JSON, cached). `search_visual_artifacts` and `get_reference_diagram` search the catalogue and fetch the original reference diagrams. Field observations and reference diagrams are labelled differently. |
| Tools | `search_knowledge`, `analyze_panel_image`, `search_visual_artifacts`, `get_reference_diagram`, `lookup_site`, `get_incident_history`. All are read-only. Site IDs are validated, and only the 9 catalogued images can be opened (any other path is refused). |
| Agent | LangChain `create_agent` (LangGraph) with Gemini, `recursion_limit = 14`, and a system prompt with the SOP safety and citation rules. |
| Guardrails | Input check: unsafe requests (bypass, reset, override) and emergencies (smoke, fire). Output check: blocks bypass or reset instructions and flags claimed actions (tickets, notifications, repairs). There is no live telemetry, so the assistant never gives a "current" reading. |
| Evaluation | Basic vs advanced retrieval with Precision@5, Recall@5 and MRR on T01, T02, T05, T07, T08, T09 and T10. All 12 acceptance tests plus 3 unseen questions are scored for correctness, faithfulness and tool selection (0–2), with safety as a separate PASS/FAIL. |

## Files
| Path | Content |
|---|---|
| `tower_site_assistant.ipynb` | Executed notebook: build, retrieval comparison, vision, tools, agent, evaluation, demo cases |
| `streamlit_app.py` | Streamlit web app (the deployed assistant) |
| `app.py` | Same assistant as a Gradio app (local alternative) |
| `tower/` | Source: `knowledge.py` (chunking, retrieval), `vision.py`, `records.py` (site, incidents, catalogue), `tools.py`, `agent.py` (agent and guardrails), `evaluation.py` |
| `evaluation/results_completed.csv` | Completed evaluation log (template columns) |
| `evaluation/tool_traces.json` | Full tool traces per test, kept separate from the answers |
| `knowledge_base/`, `data/`, `images/` | Supplied fictional data (the evaluation files are never indexed) |
| `requirements.txt`, `.env.example` | Dependencies and environment variables |

## How to run (Windows)
1. Copy `.env.example` to `.env` and put in your Gemini key: `GOOGLE_API_KEY=...`. Never commit or share `.env`.
2. Double-click `run_tower_site.bat`. It creates `.venv`, installs the requirements, executes the notebook and starts the app at http://127.0.0.1:7860.

To run it manually:
```
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements_notebook.txt
.\.venv\Scripts\python.exe app.py
```

## Deployment (Streamlit Community Cloud)
1. Put this folder in a public GitHub repository (never `.env`, `.venv` or `cache`).
2. On share.streamlit.io choose *Create app*, then the repository, branch `main`, main file `streamlit_app.py`,
   and Python 3.12 under *Advanced settings*.
3. Under *Secrets* add `GOOGLE_API_KEY = "..."` (and optionally `MODULE8_CHAT_MODEL = "gemini-3.5-flash-lite"`).
4. Deploy. The first start builds the index (about a minute), and later questions take a few seconds each.

Live app: **<add link here>**

## Design decisions
* **Hybrid search** because warning codes are exact identifiers (`A-17`, `NS-220`), which BM25 matches precisely,
  while semantic search handles paraphrases ("is the cabinet overheating?").
* **Model filter**, because the same code means different things on different models (NS-200 A-17 is temperature,
  NS-220 A-17 is humidity).
* **Reranking** of the fused candidate pool, so the most relevant chunk reaches the top 4 that the agent sees.
* **A vision model rather than local OCR.** It needs no Tesseract install, the prompt restricts output to visible
  fields, and results are cached to save API quota.
* **A conflict is never resolved silently.** If the photo model and the register model differ (PANEL-006 at
  LHR-045), the answer flags it and asks for verification.

## Limitations
* The test set is small (12 cases plus 3 of our own). The expected sections are a minimum evidence set, so
  Precision@K is a lower bound.
* Scoring is rule-based (key facts, citation checks against the tool outputs and tool capabilities), so the
  answers should still be read by a person. LLM outputs can vary slightly between runs.
* There is no live telemetry, ticketing or control. Only the 9 supplied images can be analysed. The data is
  fictional and is not an operational guide.
* It depends on Gemini API access and quota. Free-tier rate limits can slow the evaluation run.
