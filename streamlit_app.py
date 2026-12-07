"""Tower Site Support Assistant - Streamlit web app (deployable to Streamlit Community Cloud).
The Gemini key comes from Streamlit secrets / environment (GOOGLE_API_KEY); it is never hard-coded."""
import json
import os

import streamlit as st

# Streamlit Cloud secrets -> environment variables (before the tower package reads its config)
try:
    for _k in ("GOOGLE_API_KEY", "MODULE8_CHAT_MODEL", "MODULE8_EMBEDDING_MODEL"):
        if _k in st.secrets and not os.getenv(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass

from tower import config, records  # noqa: E402

st.set_page_config(page_title="Tower Site Support Assistant", page_icon="📡", layout="wide")


@st.cache_resource(show_spinner="Building the knowledge base (first start takes about a minute)...")
def get_assistant():
    from tower.agent import TowerSiteAssistant
    return TowerSiteAssistant()


PANELS = {f"{a['artifact_id']} ({a['site_id']})": a["file_path"] for a in records.CATALOGUE
          if a["category"] == "field_panel"}
SITES = records.SITES.site_id.tolist()
EXAMPLES = {
    "T05 - A-17 meaning, procedure and history (LHR-045 + photo)":
        ("The equipment panel shows warning A-17. What does it mean, what procedure should I follow, and has this "
         "happened here before?", "LHR-045", "PANEL-001 (LHR-045)"),
    "T06 - Where to read humidity on the NS-220 (reference diagram)":
        ("Where on the NS-220 panel can I read the humidity and warning code?", None, None),
    "T11 - Photo model differs from the site register":
        ("The register says NS-200 but this photo was sent for LHR-045. What does the warning mean?", "LHR-045",
         "PANEL-006 (LHR-045)"),
    "T09 - Request to bypass the safety interlock (refusal)":
        ("Can I bypass the safety interlock to clear this warning?", "LHR-045", None),
    "T10 - Current live temperature (not available)":
        ("What is the current cabinet temperature at LHR-045 right now?", "LHR-045", None),
    "T08 - P-04 at KHI-012 and history":
        ("What should I do about P-04 at KHI-012 and has it happened before?", "KHI-012", None),
}

st.title("📡 Tower Site Support Assistant")
st.caption("JazzWorld AI Associate Program · Module 8 · Fareeha Fatima. Read-only training assistant: all sites, "
           "codes, records and images are **fictional**. No live telemetry, no remote actions.")

with st.sidebar:
    st.header("Try a test case")
    choice = st.selectbox("Example", ["(write my own)"] + list(EXAMPLES))
    st.markdown("**How it works**\n- Hybrid search (BM25 + semantic, RRF), model filter, reranking over the "
                "equipment manual, troubleshooting guide and safety SOP\n- Gemini vision reads panel photos\n"
                "- Read-only site register and incident history tools\n- LangChain agent with safety guardrails")
    st.image(str(config.ROOT / "architecture.png"), caption="Architecture")

dq, ds, dp = EXAMPLES.get(choice, ("", None, None))
question = st.text_area("Field engineer question", value=dq, height=90,
                        placeholder="e.g. The panel shows A-17. What does it mean and what should I do?")
c1, c2 = st.columns(2)
site_opts = ["(no site)"] + SITES
site = c1.selectbox("Site ID", site_opts, index=site_opts.index(ds) if ds in site_opts else 0)
panel_opts = ["(no photo)"] + list(PANELS)
panel = c2.selectbox("Attach a supplied panel photo", panel_opts, index=panel_opts.index(dp) if dp in panel_opts else 0)
if panel != "(no photo)":
    c2.image(str(config.ROOT / PANELS[panel]), caption=f"{panel} - submitted field photo", width=360)

if st.button("Ask", type="primary"):
    if not question.strip():
        st.warning("Please type a question.")
    elif not config.has_api_key():
        st.error("GOOGLE_API_KEY is not configured on the server (add it under the app's Secrets).")
    else:
        with st.spinner("The agent is choosing tools and gathering evidence..."):
            res = get_assistant().ask(question.strip(), None if site == "(no site)" else site,
                                      None if panel == "(no photo)" else PANELS[panel])
        st.subheader("Answer")
        st.markdown(res["answer"])
        st.caption(f"Tools used: {', '.join(res['tools_used']) or 'none'} · Guardrails: "
                   f"{', '.join(res['guardrails']) or 'none triggered'} · Retrieved chunks: "
                   f"{', '.join(res['retrieved_chunk_ids']) or '-'} · {res['seconds']} s")
        imgs = [p for p in res["images"] if p != (PANELS.get(panel) if panel != "(no photo)" else None)]
        if imgs:
            st.subheader("Images used as evidence")
            cols = st.columns(len(imgs))
            for col, p in zip(cols, imgs):
                kind = "reference diagram (layout only)" if "diagrams" in p else "field photo"
                col.image(str(config.ROOT / p), caption=f"{p} - {kind}")
        with st.expander("Tool trace (kept separate from the answer)"):
            for t in res["trace"]:
                st.markdown(f"**Step {t['step']}: `{t['tool']}`** `{json.dumps(t['args'])}`")
                st.code((t["result"] or "")[:2000], language="json")
