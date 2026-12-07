"""Read-only access to the site register, incident history and artifact catalogue (with validation)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from . import config

SITE_RE = re.compile(r"^[A-Z]{3}-\d{3}$")
ARTIFACT_RE = re.compile(r"^(PANEL|DIAG)-\d{3}$")

SITES = pd.read_csv(config.DATA_DIR / "site_register.csv", dtype=str).fillna("")
INCIDENTS = pd.read_csv(config.DATA_DIR / "incident_history.csv", dtype=str).fillna("")
CATALOGUE = json.loads((config.DATA_DIR / "artifact_catalogue.json").read_text(encoding="utf-8"))
CATALOGUE_BY_ID = {a["artifact_id"]: a for a in CATALOGUE}


def site_lookup(site_id: str) -> dict:
    sid = (site_id or "").strip().upper()
    if not SITE_RE.match(sid):
        return {"status": "invalid_site_id", "message": f"'{site_id}' is not a valid site ID (expected e.g. LHR-045)."}
    row = SITES[SITES.site_id == sid]
    if row.empty:
        return {"status": "not_found", "site_id": sid, "message": "Site not in the supplied site register."}
    rec = row.iloc[0].to_dict()
    rec["status"] = "found"
    rec["note"] = "Register shows the RECORDED installation; it does not prove what is installed today."
    return rec


def incident_history(site_id: str, warning_code: str | None = None, equipment_model: str | None = None) -> dict:
    sid = (site_id or "").strip().upper()
    if not SITE_RE.match(sid):
        return {"status": "invalid_site_id", "message": f"'{site_id}' is not a valid site ID."}
    df = INCIDENTS[INCIDENTS.site_id == sid]
    filters = {"site_id": sid}
    if warning_code:
        code = warning_code.strip().upper()
        df = df[df.warning_code == code]
        filters["warning_code"] = code
    if equipment_model:
        model = equipment_model.strip().upper()
        df = df[df.equipment_model == model]
        filters["equipment_model"] = model
    if df.empty:
        others = INCIDENTS[INCIDENTS.site_id == sid][["incident_id", "warning_code", "equipment_model", "observed_date"]]
        return {"status": "no_match", "filters": filters,
                "message": "No matching record exists in the supplied incident dataset "
                           "(this does not prove the event never happened).",
                "other_incidents_at_site_not_matching": others.to_dict(orient="records")}
    return {"status": "found", "filters": filters, "count": len(df),
            "incidents": df.to_dict(orient="records"),
            "note": "Historical records only - not live telemetry and not a confirmed cause of a new warning."}


def resolve_artifact(artifact_or_path: str) -> tuple[dict | None, Path | None, str]:
    """Accept an artifact ID (PANEL-001) or a catalogued relative path; refuse anything else."""
    key = (artifact_or_path or "").strip().replace("\\", "/")
    art = None
    if ARTIFACT_RE.match(key.upper()):
        art = CATALOGUE_BY_ID.get(key.upper())
    else:
        art = next((a for a in CATALOGUE if a["file_path"] == key.lstrip("./")), None)
    if art is None:
        return None, None, "Unknown artifact. Only the nine catalogued images (PANEL-001..006, DIAG-001..003) may be opened."
    path = (config.ROOT / art["file_path"]).resolve()
    if config.IMAGE_DIR.resolve() not in path.parents or not path.exists():
        return None, None, "File path outside the supplied images folder - refused."
    return art, path, "ok"


def search_catalogue(query: str, equipment_model: str | None = None, category: str | None = None) -> list[dict]:
    words = set(re.findall(r"[a-z0-9-]+", (query or "").lower()))
    out = []
    for a in CATALOGUE:
        if equipment_model and a["equipment_model"].upper() != equipment_model.strip().upper():
            continue
        if category and a["category"] != category:
            continue
        hay = " ".join([a["artifact_id"], a["category"], a["equipment_model"], a["description"],
                        " ".join(a["tags"]), a["site_id"] or ""]).lower()
        score = sum(1 for w in words if w in hay)
        out.append((score, a))
    out.sort(key=lambda x: -x[0])
    return [{k: a[k] for k in ("artifact_id", "category", "equipment_model", "site_id", "description", "file_path")}
            for s, a in out[:5] if s > 0 or not words]
