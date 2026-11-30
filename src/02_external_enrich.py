"""Vaihe 3a: Taustatietojen, puoluevärien ja avoimien perusteluiden rikastaminen ja yhdistäminen."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CANDIDATES_DIR = RAW_DIR / "candidates"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Ylen viralliset puoluevärit SPEC.md-määrittelyn mukaisesti
OFFICIAL_PARTY_COLORS: Dict[str, str] = {
    "KOK": "#006288",
    "SDP": "#E11931",
    "VIHR": "#61BF1A",
    "PS": "#FFD500",
    "VAS": "#BF1E24",
    "RKP": "#FFDD93",
    "KESK": "#349A2B",
    "KD": "#18359B",
    "LIIK": "#AE2573",
}


def normalize_party_short(short_raw: str, name_fi: str = "") -> str:
    """Normalisoi puolueen lyhenteen (esim. 'Kesk.' -> 'KESK', 'Kok.' -> 'KOK')."""
    cleaned = (short_raw or "").strip().rstrip(".").upper()
    mapping = {
        "KOK": "KOK",
        "SDP": "SDP",
        "VIHR": "VIHR",
        "PS": "PS",
        "VAS": "VAS",
        "RKP": "RKP",
        "SFP": "RKP",
        "KESK": "KESK",
        "KD": "KD",
        "LIIK": "LIIK",
        "LN": "LIIK",
    }
    if cleaned in mapping:
        return mapping[cleaned]
    name_upper = (name_fi or "").upper()
    for key, val in [
        ("KOKOOMUS", "KOK"),
        ("SOSIALIDEMOKRAAT", "SDP"),
        ("VIHRE", "VIHR"),
        ("PERUSSUOMALAI", "PS"),
        ("VASEMMISTO", "VAS"),
        ("RUOTSALAINEN", "RKP"),
        ("KESKUSTA", "KESK"),
        ("KRISTILLISDEMOKRAAT", "KD"),
        ("LIIKE NYT", "LIIK"),
    ]:
        if key in name_upper:
            return val
    return cleaned or "MUUT"


def extract_localized_text(field: Any) -> str:
    """Poimii suomen-, ruotsin- tai englanninkielisen tekstin sanakirjasta tai merkkijonosta."""
    if not field:
        return ""
    if isinstance(field, str):
        return field.strip()
    if isinstance(field, dict):
        for k in ("fi", "name_fi", "text_fi", "se", "sv", "name_sv", "en", "name_en"):
            if field.get(k) and str(field.get(k)).strip():
                return str(field.get(k)).strip()
    return ""


def clean_question_text(text: str) -> str:
    """Poistaa Ylen vaalikoneen {{Mistä on kyse?,...}} -apuviitteet ja ylimääräiset rivinvaihdot."""
    cleaned = re.sub(r"\s*\{\{.*?\}\}", "", text or "", flags=re.DOTALL)
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_candidate_age(raw_age: Any, election_year: int = 2023) -> Optional[int]:
    """Muuntaa joko syntymävuoden (esim. 1966 tai {'name_fi': '1965'}) tai iän iäksi vuosina."""
    if raw_age is None:
        return None
    if isinstance(raw_age, dict):
        raw_age = extract_localized_text(raw_age)
    try:
        val = int(str(raw_age).strip())
    except (TypeError, ValueError):
        return None
    if 1900 <= val <= election_year:
        return election_year - val
    if 18 <= val <= 110:
        return val
    return None


def enrich_candidates() -> List[Dict[str, Any]]:
    """Yhdistää ehdokasprofiilit, puoluetiedot, kysymystekstit ja avoimet perustelut."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    parties_path = RAW_DIR / "parties.json"
    questions_path = RAW_DIR / "questions.json"
    candidates_list_path = RAW_DIR / "candidates_list.json"

    parties_map: Dict[int, Dict[str, Any]] = {}
    if parties_path.exists():
        with parties_path.open("r", encoding="utf-8") as f:
            for p in json.load(f):
                pid = int(p["id"])
                short_code = normalize_party_short(p.get("short_name_fi", ""), p.get("name_fi", ""))
                color = OFFICIAL_PARTY_COLORS.get(short_code) or p.get("color") or "#7F7F7F"
                parties_map[pid] = {
                    "party_id": pid,
                    "party_short": short_code,
                    "party_name": p.get("name_fi") or p.get("official_name_fi") or short_code,
                    "party_color": color,
                }

    questions_map: Dict[int, Dict[str, str]] = {}
    if questions_path.exists():
        with questions_path.open("r", encoding="utf-8") as f:
            for cat in json.load(f):
                cat_name = cat.get("name_fi") or "Yleinen"
                for q in cat.get("questions", []):
                    qid = int(q["id"])
                    raw_q_text = q.get("text_fi") or q.get("text_sv") or f"Kysymys {qid}"
                    questions_map[qid] = {
                        "category": cat_name,
                        "question_text": clean_question_text(raw_q_text),
                    }

    candidate_files = sorted(CANDIDATES_DIR.glob("*.json"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0)
    if not candidate_files and candidates_list_path.exists():
        logger.warning("Yksittäisiä ehdokastiedostoja ei löytynyt, käytetään candidates_list.json-tiedostoa.")
        with candidates_list_path.open("r", encoding="utf-8") as f:
            raw_candidates = json.load(f)
    else:
        raw_candidates = []
        for cf in candidate_files:
            try:
                with cf.open("r", encoding="utf-8") as f:
                    raw_candidates.append(json.load(f))
            except Exception as exc:
                logger.warning("Ohitetaan virheellinen ehdokastiedosto %s: %s", cf, exc)

    enriched_list: List[Dict[str, Any]] = []
    for cand in raw_candidates:
        cid = int(cand["id"])
        first_name = str(cand.get("first_name", "")).strip()
        last_name = str(cand.get("last_name", "")).strip()
        full_name = f"{first_name} {last_name}".strip()
        party_id = cand.get("party_id")
        p_info = parties_map.get(int(party_id)) if party_id is not None and int(party_id) in parties_map else {
            "party_id": party_id,
            "party_short": "MUUT",
            "party_name": "Muut ryhmät",
            "party_color": "#7F7F7F",
        }

        info = cand.get("info") or {}
        age = parse_candidate_age(info.get("age"), election_year=2023)
        gender = extract_localized_text(info.get("gender"))
        education = extract_localized_text(info.get("education"))
        occupation = extract_localized_text(info.get("occupation"))

        # Poliittinen kokemus ja luottamustehtävät (tukee sekä 2023 political_experience että 2025 representative)
        rep_labels: List[str] = []
        pol_exp_text = extract_localized_text(info.get("political_experience"))
        if pol_exp_text:
            rep_labels.append(pol_exp_text)
        rep_items = info.get("representative") or []
        if isinstance(rep_items, list):
            for r in rep_items:
                txt = extract_localized_text(r)
                if txt and txt.lower() not in ("ei mikään näistä", "none of the above", "inget av dessa"):
                    rep_labels.append(txt)
        rep_other = extract_localized_text(info.get("representative_other"))
        if rep_other:
            rep_labels.append(rep_other)
        political_experience = "; ".join(rep_labels) if rep_labels else "Ei ilmoitettua poliittista kokemusta"
        is_incumbent = any(
            kw in political_experience.lower()
            for kw in ("kansanedustaja", "ministeri", "valtuutettu", "varavaltuutettu", "mep")
        )

        # Vaalilupaukset, vaaliteemat ja esittelyt
        promises: List[str] = []
        for idx in (1, 2, 3):
            p_txt = extract_localized_text(info.get(f"election_promise_{idx}"))
            if p_txt:
                promises.append(p_txt)

        theme_items = info.get("election_theme") or []
        election_themes: List[str] = []
        if isinstance(theme_items, list):
            for t in theme_items:
                t_txt = extract_localized_text(t)
                if t_txt:
                    election_themes.append(t_txt)

        municipality_pitch = extract_localized_text(info.get("municipality_fix"))
        life_values = extract_localized_text(info.get("lifevalues")) or ", ".join(election_themes)

        lr_axis = info.get("left_right_axis") or {}
        lc_axis = info.get("liberal_conservative_axis") or {}
        self_lr = lr_axis.get("target_value") if isinstance(lr_axis, dict) else None
        self_lc = lc_axis.get("target_value") if isinstance(lc_axis, dict) else None

        # Avoimet perustelut teemoittain
        raw_answers = cand.get("answers") or {}
        explanations_by_theme: List[Dict[str, Any]] = []
        if isinstance(raw_answers, dict):
            for qid_str, ans_obj in raw_answers.items():
                try:
                    qid = int(qid_str)
                except (TypeError, ValueError):
                    continue
                if not isinstance(ans_obj, dict):
                    continue
                expl = (
                    ans_obj.get("explanation_fi")
                    or ans_obj.get("explanation_sv")
                    or ans_obj.get("explanation_en")
                    or ans_obj.get("explanation")
                    or ans_obj.get("comment")
                )
                if expl and str(expl).strip():
                    q_meta = questions_map.get(qid, {"category": "Muu teema", "question_text": f"Kysymys {qid}"})
                    explanations_by_theme.append(
                        {
                            "question_id": qid,
                            "category": q_meta["category"],
                            "question_text": q_meta["question_text"],
                            "answer": ans_obj.get("answer"),
                            "explanation": str(expl).strip(),
                        }
                    )
        elif isinstance(raw_answers, list):
            for ans_obj in raw_answers:
                if not isinstance(ans_obj, dict):
                    continue
                qid = int(ans_obj.get("question_id") or ans_obj.get("id") or 0)
                expl = ans_obj.get("explanation_fi") or ans_obj.get("explanation") or ans_obj.get("comment")
                if expl and str(expl).strip():
                    q_meta = questions_map.get(qid, {"category": "Muu teema", "question_text": f"Kysymys {qid}"})
                    explanations_by_theme.append(
                        {
                            "question_id": qid,
                            "category": q_meta["category"],
                            "question_text": q_meta["question_text"],
                            "answer": ans_obj.get("answer"),
                            "explanation": str(expl).strip(),
                        }
                    )

        enriched_list.append(
            {
                "candidate_id": cid,
                "election_number": cand.get("election_number"),
                "first_name": first_name,
                "last_name": last_name,
                "full_name": full_name,
                **p_info,
                "age": age,
                "gender": gender,
                "education": education,
                "occupation": occupation,
                "political_experience": political_experience,
                "is_incumbent": is_incumbent,
                "self_reported_left_right": self_lr,
                "self_reported_lib_cons": self_lc,
                "election_promises": promises,
                "election_themes": election_themes,
                "municipality_pitch": municipality_pitch,
                "life_values": life_values,
                "answers": raw_answers,
                "explanations_by_theme": explanations_by_theme,
            }
        )

    out_path = PROCESSED_DIR / "candidates_enriched.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(enriched_list, f, ensure_ascii=False, indent=2)
    logger.info("Rikastettu %d ehdokkaan tiedot tallennettu kohteeseen %s", len(enriched_list), out_path)
    return enriched_list


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    enrich_candidates()
