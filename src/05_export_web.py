"""Vie analysoidun 2023 eduskuntavaaliaineiston ja Plotly.js-kirjaston staattiseen public/-kansioon Firebase Hostingia varten."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import shutil
from typing import Any, Dict, List

import pandas as pd
import plotly

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "helsinki_analyzed.parquet"
PUBLIC_DIR = PROJECT_ROOT / "public"
VENDOR_DIR = PUBLIC_DIR / "vendor"
OUT_JSON = PUBLIC_DIR / "data.json"

MAJOR_PARTIES_ORDER = ["KOK", "VIHR", "SDP", "VAS", "PS", "RKP", "KESK", "KD", "LIIK", "LIB"]


def _safe_json_loads(raw: Any, default: Any) -> Any:
    if isinstance(raw, (list, dict)):
        return raw
    if not raw or pd.isna(raw):
        return default
    try:
        return json.loads(str(raw))
    except Exception:
        return default


def export_web_data() -> Path:
    """Lukee helsinki_analyzed.parquet-tiedoston ja kirjoittaa tiiviin public/data.json-tiedoston sekä kopioi plotly.min.js:n."""
    if not PARQUET_PATH.exists():
        raise FileNotFoundError(f"Tiedostoa {PARQUET_PATH} ei löytynyt. Aja ensin dataputki (01..04).")

    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    VENDOR_DIR.mkdir(parents=True, exist_ok=True)

    # Kopioidaan ensimmäisen osapuolen Plotly.js Firebase Hosting -CDN:ään (ei ulkoisia CDN-riippuvuuksia)
    plotly_src = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    plotly_dst = VENDOR_DIR / "plotly.min.js"
    if plotly_src.exists() and (not plotly_dst.exists() or plotly_dst.stat().st_size != plotly_src.stat().st_size):
        shutil.copy2(plotly_src, plotly_dst)
        logger.info("Kopioitu %s -> %s", plotly_src.name, plotly_dst)

    df = pd.read_parquet(PARQUET_PATH)
    questions_index: Dict[str, Dict[str, str]] = {}
    candidates: List[Dict[str, Any]] = []

    for _, row in df.iterrows():
        raw_expl = _safe_json_loads(row.get("explanations_by_theme"), [])
        compact_expl: List[List[Any]] = []
        for item in raw_expl:
            qid_str = str(item.get("question_id", ""))
            if qid_str and qid_str not in questions_index:
                questions_index[qid_str] = {
                    "cat": str(item.get("category") or "Yleinen"),
                    "text": str(item.get("question_text") or f"Kysymys {qid_str}"),
                }
            compact_expl.append([qid_str, item.get("answer"), str(item.get("explanation") or "")])

        candidates.append(
            {
                "id": int(row["candidate_id"]),
                "num": int(row["election_number"]) if pd.notna(row["election_number"]) else None,
                "first_name": str(row.get("first_name") or ""),
                "last_name": str(row.get("last_name") or ""),
                "name": str(row.get("full_name") or ""),
                "party": str(row.get("party_short") or "MUUT"),
                "party_name": str(row.get("party_name") or "Muut"),
                "color": str(row.get("party_color") or "#7F7F7F"),
                "age": int(row["age"]) if pd.notna(row["age"]) else None,
                "occupation": str(row.get("occupation") or ""),
                "education": str(row.get("education") or ""),
                "experience": str(row.get("political_experience") or ""),
                "incumbent": bool(row.get("is_incumbent", False)),
                "has_text": bool(row.get("has_explanations", False)),
                "expl_count": int(row.get("explanation_count") or 0),
                "x_num": round(float(row["x_num"]), 4),
                "y_num": round(float(row["y_num"]), 4),
                "x_qual": round(float(row["x_qual"]), 4),
                "y_qual": round(float(row["y_qual"]), 4),
                "shift": round(float(row["shift_distance"]), 4),
                "style": str(row.get("rhetorical_style") or ""),
                "nuances": str(row.get("contradictions_or_nuances") or ""),
                "summary": str(row.get("qualitative_summary") or ""),
                "themes": _safe_json_loads(row.get("helsinki_focus_themes"), []),
                "promises": _safe_json_loads(row.get("election_promises"), []),
                "explanations": compact_expl,
            }
        )

    parties_present = sorted(set(c["party"] for c in candidates))
    ordered_parties = [p for p in MAJOR_PARTIES_ORDER if p in parties_present] + sorted(
        [p for p in parties_present if p not in MAJOR_PARTIES_ORDER]
    )

    payload = {
        "meta": {
            "election": "Eduskuntavaalit 2023",
            "constituency": "Helsingin vaalipiiri",
            "source": "Yle Vaalikone 2023 (avoin rajapinta)",
            "total_candidates": len(candidates),
            "ordered_parties": ordered_parties,
            "default_parties": [p for p in MAJOR_PARTIES_ORDER if p in ordered_parties],
        },
        "questions": questions_index,
        "candidates": candidates,
    }

    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    size_kb = OUT_JSON.stat().st_size / 1024.0
    logger.info("Viety %d ehdokasta (%d kysymystä) tiedostoon %s (%.1f Kt)", len(candidates), len(questions_index), OUT_JSON, size_kb)
    return OUT_JSON


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    export_web_data()
