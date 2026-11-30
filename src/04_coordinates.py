"""Vaihe 2 & 4: Ylen poliittinen koordinaatisto (Arvokartta / Nelikenttä) ja hybridipisteytys.

Akselit skaalattuna välille [-1.0, +1.0]:
- X-akseli (Talous): Vasemmisto (-1.0) <---> Oikeisto (+1.0)
- Y-akseli (Arvot / GAL-TAN): Liberaali / Vihreä / GAL (-1.0) <---> Konservatiivi / TAN (+1.0)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
LLM_CACHE_DIR = PROJECT_ROOT / "data" / "llm_cache"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


@dataclass(frozen=True)
class QuestionMapping:
    """Yksittäisen vaalikonekysymyksen kytkentä arvokartan akseliin ja suuntaan."""

    question_id: int
    axis: str  # "X" (Talous) tai "Y" (Arvot / GAL-TAN)
    polarity: int  # +1 tai -1
    weight: float = 1.0
    theme: str = "Yleinen"


# Eksplisiittinen luokittelu Ylen Eduskuntavaalit 2023 (Helsingin vaalipiiri) vaalikonekysymyksille:
# X-akseli: -1 = Vasemmisto (julkiset palvelut, verotus, tulonsiirrot), +1 = Oikeisto (menokuri, markkinat, yksityinen vastuu)
# Y-akseli: -1 = Liberaali/Vihreä (GAL: ilmasto, moniarvoisuus, yksilönvapaus, avoin maahanmuutto), +1 = Konservatiivi (TAN: perinteet, tiukka maahanmuutto/päihdepolitiikka, autoilu)
DEFAULT_QUESTION_MAPPINGS: Dict[int, QuestionMapping] = {
    # X-akseli (Talous: -1 Vasemmisto ... +1 Oikeisto)
    1: QuestionMapping(1, "X", +1, 1.6, "Valtiontalous ja menokuri"),
    2: QuestionMapping(2, "X", -1, 1.5, "Velkaantuminen ja julkiset palvelut"),
    3: QuestionMapping(3, "X", -1, 1.5, "Pääomatuloverotus"),
    5: QuestionMapping(5, "X", +1, 1.4, "Ansiosidonnainen työttömyysturva"),
    6: QuestionMapping(6, "X", +1, 1.4, "Sosiaaliturva ja kannustimet"),
    16: QuestionMapping(16, "X", +1, 1.0, "Julkiset palvelut syrjäseuduilla"),
    28: QuestionMapping(28, "X", +1, 1.1, "Työmarkkinoiden saatavuusharkinta"),
    45: QuestionMapping(45, "X", -1, 1.0, "Maksuton terapia nuorille"),
    46: QuestionMapping(46, "X", +1, 1.3, "Korkeakoulujen lukukausimaksut"),
    48: QuestionMapping(48, "X", -1, 1.1, "Takuueläke ja tulonsiirrot"),
    # Y-akseli (Arvot / GAL-TAN: -1 Liberaali/Vihreä ... +1 Konservatiivi)
    8: QuestionMapping(8, "Y", -1, 1.3, "Päihdepolitiikka ja yksilönvapaus"),
    9: QuestionMapping(9, "Y", -1, 1.5, "Yhdenvertaisuus ja sukupuoli"),
    11: QuestionMapping(11, "Y", -1, 1.3, "Ilmasto ja maataloustuet"),
    12: QuestionMapping(12, "Y", +1, 1.3, "Päihdepolitiikka (käyttöhuoneet)"),
    15: QuestionMapping(15, "Y", +1, 1.4, "Polttoaineverotus ja autoilu"),
    18: QuestionMapping(18, "Y", +1, 1.3, "Turkistarhaus ja perinteiset elinkeinot"),
    21: QuestionMapping(21, "Y", -1, 1.4, "Metsähakkuut ja hiilinielut"),
    22: QuestionMapping(22, "Y", -1, 1.2, "Kulutuksen ympäristöohjaus"),
    23: QuestionMapping(23, "Y", -1, 1.3, "Luonnontilaisten metsien suojelu"),
    24: QuestionMapping(24, "Y", -1, 1.5, "Ilmastopolitiikan edelläkävijyys"),
    26: QuestionMapping(26, "Y", +1, 1.6, "Kiintiöpakolaiset"),
    27: QuestionMapping(27, "Y", -1, 1.3, "Työperäinen maahanmuutto"),
    40: QuestionMapping(40, "Y", +1, 1.0, "Kielipolitiikka (ruotsin kieli)"),
    90: QuestionMapping(90, "Y", -1, 1.2, "Helsingin seudun ruuhkamaksut"),
    91: QuestionMapping(91, "Y", -1, 0.9, "Kielivaatimukset ja työvoima"),
}

# Ei-ideologiset tai akseleihin sitoutumattomat 2023 kysymykset (esim. liikunta peruskoulussa, Ahvenanmaa, kansanäänestykset)
EXCLUDED_QUESTION_IDS = {34, 36, 39, 49, 89}


def clamp_coordinate(value: float) -> float:
    """Pakottaa koordinaatin aina suljetulle välille [-1.0, 1.0]."""
    if value is None or np.isnan(value):
        return 0.0
    return float(max(-1.0, min(1.0, round(float(value), 6))))


def scale_likert_answer(answer: Optional[Union[int, float]], polarity: int) -> Optional[float]:
    """Muuntaa Likert-vastauksen (1..5) välille [-1.0, 1.0] kaavalla:
    s_i = polariteetti_i * ((vastaus_i - 3) / 2)

    Palauttaa None, jos vastaus puuttuu tai on asteikon [1, 5] ulkopuolella.
    """
    if answer is None:
        return None
    try:
        val = float(answer)
    except (TypeError, ValueError):
        return None
    if np.isnan(val) or val < 1.0 or val > 5.0:
        return None
    if polarity not in (-1, 1):
        raise ValueError(f"Polariteetin tulee olla +1 tai -1, saatiin: {polarity}")
    score = polarity * ((val - 3.0) / 2.0)
    return clamp_coordinate(score)


def normalize_answers(
    raw_answers: Union[Dict[str, Any], List[Dict[str, Any]], None]
) -> Dict[int, Dict[str, Any]]:
    """Normalisoi sekä sanakirja- että listamuotoisen `answers`-rakenteen muotoon:
    {question_id (int): {"answer": Optional[int], "explanation": Optional[str]}}
    """
    normalized: Dict[int, Dict[str, Any]] = {}
    if not raw_answers:
        return normalized

    if isinstance(raw_answers, dict):
        items: Iterable[Tuple[Any, Any]] = raw_answers.items()
        for k, v in items:
            try:
                qid = int(k)
            except (TypeError, ValueError):
                continue
            if isinstance(v, dict):
                ans_val = v.get("answer")
                expl = (
                    v.get("explanation_fi")
                    or v.get("explanation")
                    or v.get("comment")
                    or v.get("explanation_sv")
                    or v.get("explanation_en")
                )
            else:
                ans_val = v
                expl = None
            clean_expl = str(expl).strip() if expl and str(expl).strip() else None
            normalized[qid] = {"answer": ans_val, "explanation": clean_expl}

    elif isinstance(raw_answers, list):
        for item in raw_answers:
            if not isinstance(item, dict):
                continue
            raw_qid = item.get("question_id") or item.get("questionId") or item.get("id")
            try:
                qid = int(raw_qid)
            except (TypeError, ValueError):
                continue
            ans_val = item.get("answer") or item.get("value")
            expl = (
                item.get("explanation_fi")
                or item.get("explanation")
                or item.get("comment")
                or item.get("explanation_sv")
                or item.get("explanation_en")
            )
            if isinstance(expl, dict):
                expl = expl.get("fi") or expl.get("sv") or expl.get("en")
            clean_expl = str(expl).strip() if expl and str(expl).strip() else None
            normalized[qid] = {"answer": ans_val, "explanation": clean_expl}

    return normalized


def build_question_mappings_from_raw(
    raw_questions: Optional[List[Dict[str, Any]]] = None,
) -> Dict[int, QuestionMapping]:
    """Rakentaa kysymyskartoituksen yhdistäen tunnetut ID:t ja avainsanapohjaisen varaluokittelun."""
    mappings = dict(DEFAULT_QUESTION_MAPPINGS)
    if not raw_questions:
        return mappings

    for cat in raw_questions:
        cat_name = str(cat.get("name_fi") or cat.get("name", "")).lower()
        questions = cat.get("questions", []) if isinstance(cat, dict) else []
        for q in questions:
            qid = int(q["id"])
            if qid in mappings or qid in EXCLUDED_QUESTION_IDS:
                continue
            text = str(q.get("text_fi") or q.get("text", "")).lower()
            # Varaluokittelu uusille/tuntemattomille kysymyksille
            if any(w in text or w in cat_name for w in ("vero", "talous", "leikka", "sääst", "yksityis", "lukukausimaksu", "velka")):
                polarity = +1 if any(w in text for w in ("leikka", "sääst", "lukukausimaksu", "lyhentää", "vähentämällä")) else -1
                mappings[qid] = QuestionMapping(qid, "X", polarity, 1.0, cat.get("name_fi", "Talous"))
            elif any(w in text or w in cat_name for w in ("ilmasto", "ympäristö", "maahanmuutto", "pakolais", "sukupuoli", "kannabis", "turkis", "metsä")):
                polarity = +1 if any(w in text for w in ("vähemmän kiintiö", "sallia", "ei pidä", "alennettava", "vapaaehtoiseksi")) else -1
                mappings[qid] = QuestionMapping(qid, "Y", polarity, 1.0, cat.get("name_fi", "Arvot"))
    return mappings


def compute_numerical_coordinates(
    raw_answers: Union[Dict[str, Any], List[Dict[str, Any]], None],
    mappings: Optional[Dict[int, QuestionMapping]] = None,
) -> Tuple[float, float, int, int]:
    """Laskee ehdokkaan painotetut numeeriset koordinaatit (X_num, Y_num) välille [-1.0, 1.0].

    Palauttaa: (x_num, y_num, x_answered_count, y_answered_count)
    """
    active_mappings = mappings if mappings is not None else DEFAULT_QUESTION_MAPPINGS
    normalized = normalize_answers(raw_answers)

    x_scores: List[float] = []
    x_weights: List[float] = []
    y_scores: List[float] = []
    y_weights: List[float] = []

    for qid, ans_data in normalized.items():
        mapping = active_mappings.get(qid)
        if mapping is None:
            continue
        scaled = scale_likert_answer(ans_data.get("answer"), mapping.polarity)
        if scaled is None:
            continue
        if mapping.axis.upper() == "X":
            x_scores.append(scaled * mapping.weight)
            x_weights.append(mapping.weight)
        elif mapping.axis.upper() == "Y":
            y_scores.append(scaled * mapping.weight)
            y_weights.append(mapping.weight)

    x_num = clamp_coordinate(sum(x_scores) / sum(x_weights)) if x_weights else 0.0
    y_num = clamp_coordinate(sum(y_scores) / sum(y_weights)) if y_weights else 0.0
    return x_num, y_num, len(x_weights), len(y_weights)


def count_open_explanations(
    raw_answers: Union[Dict[str, Any], List[Dict[str, Any]], None]
) -> int:
    """Laskee kuinka moneen kysymykseen ehdokas on kirjoittanut sanallisen perustelun."""
    normalized = normalize_answers(raw_answers)
    return sum(1 for item in normalized.values() if item.get("explanation"))


def compute_hybrid_coordinates(
    x_num: float,
    y_num: float,
    x_qual: Optional[float],
    y_qual: Optional[float],
    has_explanations: bool,
    alpha: float = 0.6,
) -> Tuple[float, float]:
    """Laskee yhdistetyn koordinaatin (Hybrid Score) painokertoimella alpha:
    X_total = alpha * X_num + (1 - alpha) * X_qual
    Y_total = alpha * Y_num + (1 - alpha) * Y_qual

    Jos ehdokkaalla ei ole yhtään avointa perustelua (tai laadullinen arvo puuttuu),
    asetetaan X_total = X_num ja Y_total = Y_num.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"Painokertoimen alpha tulee olla välillä [0.0, 1.0], saatiin: {alpha}")

    x_num_c = clamp_coordinate(x_num)
    y_num_c = clamp_coordinate(y_num)

    if not has_explanations or x_qual is None or y_qual is None or np.isnan(x_qual) or np.isnan(y_qual):
        return x_num_c, y_num_c

    x_qual_c = clamp_coordinate(x_qual)
    y_qual_c = clamp_coordinate(y_qual)

    x_total = clamp_coordinate(alpha * x_num_c + (1.0 - alpha) * x_qual_c)
    y_total = clamp_coordinate(alpha * y_num_c + (1.0 - alpha) * y_qual_c)
    return x_total, y_total


def build_final_dataset(alpha: float = 0.6) -> pd.DataFrame:
    """Yhdistää rikastetut ehdokastiedot, numeeriset koordinaatit ja laadulliset LLM-profiilit
    sekä tallentaa lopputuloksen tiedostoon data/processed/helsinki_analyzed.parquet.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    enriched_path = PROCESSED_DIR / "candidates_enriched.json"
    if not enriched_path.exists():
        raise FileNotFoundError(
            f"Rikastettua ehdokasdataa ei löytynyt ({enriched_path}). Aja ensin 02_external_enrich.py."
        )

    with enriched_path.open("r", encoding="utf-8") as f:
        enriched_candidates: List[Dict[str, Any]] = json.load(f)

    questions_path = RAW_DIR / "questions.json"
    raw_questions = None
    questions_lookup: Dict[int, Dict[str, str]] = {}
    if questions_path.exists():
        with questions_path.open("r", encoding="utf-8") as f:
            raw_questions = json.load(f)
        for cat in raw_questions:
            cat_name = cat.get("name_fi") or "Yleinen"
            for q in cat.get("questions", []):
                qid = int(q["id"])
                txt = re.sub(r"\s*\{\{.*?\}\}", "", q.get("text_fi") or "", flags=re.DOTALL)
                questions_lookup[qid] = {
                    "category": cat_name,
                    "question_text": re.sub(r"\s+", " ", txt).strip() or f"Kysymys {qid}",
                }

    # Ladataan mahdolliset omat / simuloidut ehdokasprofiilit (esim. 2027 tavoiteprofiili)
    custom_path = PROJECT_ROOT / "data" / "custom_candidates.json"
    if custom_path.exists():
        with custom_path.open("r", encoding="utf-8") as cf:
            custom_cands: List[Dict[str, Any]] = json.load(cf)
        existing_ids = {int(c["candidate_id"]) for c in enriched_candidates}
        for cc in custom_cands:
            if int(cc["candidate_id"]) in existing_ids:
                continue
            expl_by_theme: List[Dict[str, Any]] = []
            for qid_str, ans_obj in (cc.get("answers") or {}).items():
                if not isinstance(ans_obj, dict):
                    continue
                expl = (ans_obj.get("explanation_fi") or ans_obj.get("explanation") or "").strip()
                if expl:
                    qid_int = int(qid_str)
                    q_meta = questions_lookup.get(qid_int, {"category": "Yleinen", "question_text": f"Kysymys {qid_int}"})
                    expl_by_theme.append(
                        {
                            "question_id": qid_int,
                            "category": q_meta["category"],
                            "question_text": q_meta["question_text"],
                            "answer": ans_obj.get("answer"),
                            "explanation": expl,
                        }
                    )
            cc_copy = dict(cc)
            cc_copy.setdefault("explanations_by_theme", expl_by_theme)
            enriched_candidates.append(cc_copy)

    mappings = build_question_mappings_from_raw(raw_questions)

    rows: List[Dict[str, Any]] = []
    for cand in enriched_candidates:
        cid = int(cand["candidate_id"])
        raw_answers = cand.get("answers", {})
        x_num, y_num, x_cnt, y_cnt = compute_numerical_coordinates(raw_answers, mappings)
        expl_count = count_open_explanations(raw_answers)
        has_explanations = expl_count > 0

        # Lataa laadullinen analyysi joko suoraan profiilin override-kentästä tai LLM-välimuistista
        qual_data: Optional[Dict[str, Any]] = cand.get("qualitative_override")
        llm_cache_file = LLM_CACHE_DIR / f"{cid}.json"
        if qual_data is None and llm_cache_file.exists():
            try:
                with llm_cache_file.open("r", encoding="utf-8") as lf:
                    qual_data = json.load(lf)
            except Exception as exc:
                logger.warning("Ei voitu lukea LLM-välimuistia ehdokkaalle %s: %s", cid, exc)

        if has_explanations and qual_data is not None:
            x_qual = clamp_coordinate(float(qual_data.get("x_qualitative_score", x_num)))
            y_qual = clamp_coordinate(float(qual_data.get("y_qualitative_score", y_num)))
            themes = qual_data.get("helsinki_focus_themes", [])
            rhetorical_style = qual_data.get("rhetorical_style", "Ei määritelty")
            contradictions = qual_data.get("contradictions_or_nuances", "")
            qual_summary = qual_data.get("qualitative_summary", "")
            analysis_source = qual_data.get("analysis_source", "llm")
        else:
            # Ei sanallisia perusteluita -> X_total = X_num, Y_total = Y_num
            x_qual = x_num
            y_qual = y_num
            themes = []
            rhetorical_style = "Ei sanallisia perusteluita"
            contradictions = "Ei sanallisia perusteluita vaalikonevastauksissa."
            qual_summary = "Ei sanallisia perusteluita — sijoitus perustuu puhtaasti numeerisiin vaalikonevastauksiin."
            analysis_source = "none"

        x_total, y_total = compute_hybrid_coordinates(
            x_num=x_num,
            y_num=y_num,
            x_qual=x_qual,
            y_qual=y_qual,
            has_explanations=has_explanations,
            alpha=alpha,
        )

        shift_dx = float(x_qual - x_num)
        shift_dy = float(y_qual - y_num)
        shift_distance = float(np.hypot(shift_dx, shift_dy))

        rows.append(
            {
                "candidate_id": cid,
                "election_number": cand.get("election_number"),
                "first_name": cand.get("first_name", ""),
                "last_name": cand.get("last_name", ""),
                "full_name": cand.get("full_name", ""),
                "party_id": cand.get("party_id"),
                "party_short": cand.get("party_short", "Muut"),
                "party_name": cand.get("party_name", "Muut"),
                "party_color": cand.get("party_color", "#888888"),
                "age": cand.get("age"),
                "gender": cand.get("gender", ""),
                "education": cand.get("education", ""),
                "occupation": cand.get("occupation", ""),
                "political_experience": cand.get("political_experience", ""),
                "is_incumbent": bool(cand.get("is_incumbent", False)),
                "self_reported_left_right": cand.get("self_reported_left_right"),
                "self_reported_lib_cons": cand.get("self_reported_lib_cons"),
                "election_promises": json.dumps(cand.get("election_promises", []), ensure_ascii=False),
                "municipality_pitch": cand.get("municipality_pitch", ""),
                "life_values": cand.get("life_values", ""),
                "has_explanations": has_explanations,
                "explanation_count": expl_count,
                "missing_explanations_badge": "" if has_explanations else "⚠️ Ei sanallisia perusteluita",
                "x_num": x_num,
                "y_num": y_num,
                "x_qual": x_qual,
                "y_qual": y_qual,
                "x_total": x_total,
                "y_total": y_total,
                "shift_dx": shift_dx,
                "shift_dy": shift_dy,
                "shift_distance": shift_distance,
                "x_answered_count": x_cnt,
                "y_answered_count": y_cnt,
                "helsinki_focus_themes": json.dumps(themes, ensure_ascii=False),
                "rhetorical_style": rhetorical_style,
                "contradictions_or_nuances": contradictions,
                "qualitative_summary": qual_summary,
                "analysis_source": analysis_source,
                "explanations_by_theme": json.dumps(cand.get("explanations_by_theme", []), ensure_ascii=False),
            }
        )

    df = pd.DataFrame(rows)
    output_parquet = PROCESSED_DIR / "helsinki_analyzed.parquet"
    df.to_parquet(output_parquet, index=False)
    logger.info("Tallennettu %d ehdokkaan analysoitu aineisto: %s", len(df), output_parquet)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    build_final_dataset(alpha=0.6)
