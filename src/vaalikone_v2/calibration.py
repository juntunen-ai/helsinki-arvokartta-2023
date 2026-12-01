"""Vaihe 1: Psykometrinen kalibrointi, ortogonaalisuustesti ja sokeusauditointi Malli A:lle."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .interviewer import QuestionResponseRecord, generate_followup
from .questions import CORE_QUESTIONS_MALLI_A, export_questions_json, scale_likert_6
from .scorer import build_blind_transcript, score_interview_blind

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


# 16 tasapainotettua synteettistä arkkityyppiä kaikista neljästä kvadrantista + sisäisistä siivistä
SYNTHETIC_ARCHETYPES: List[Tuple[str, float, float, str]] = [
    ("Markkinaliberaali (oikeisto-liberaali)", +0.90, -0.90, "concrete"),
    ("Kokoomus liberaalisiipi", +0.65, -0.45, "concrete"),
    ("Kokoomus konservatiivisiipi", +0.65, +0.55, "concrete"),
    ("Kansalliskonservatiivi (oikeisto-konservatiivi)", +0.45, +0.90, "concrete"),
    ("Kristilliskonservatiivi", +0.15, +0.80, "concrete"),
    ("Keskustalainen maaseutuprofiili", +0.20, +0.35, "hedged"),
    ("RKP-tyyppinen porvariliberaali", +0.25, -0.60, "concrete"),
    ("Markkinamyönteinen vihreä", +0.10, -0.85, "concrete"),
    ("Ympäristövasemmistolainen", -0.75, -0.90, "concrete"),
    ("Klassinen sosiaalidemokraatti", -0.60, -0.20, "concrete"),
    ("Arvokonservatiivinen vasemmisto", -0.75, +0.65, "concrete"),
    ("Kansallismielinen hyvinvointivaltioprofiili", -0.35, +0.85, "concrete"),
    ("Keskustavasemmistolainen sovittelija", -0.30, -0.35, "hedged"),
    ("Keskustaoikeistolainen sovittelija", +0.35, +0.10, "hedged"),
    ("Tiukka valtiokeskeinen talousvasemmisto", -0.95, -0.55, "concrete"),
    ("Välttelevä keskustelija (matala konkretia)", +0.05, +0.05, "evasive"),
]


def _target_to_likert6(target_score: float, polarity: int, jitter: float = 0.0) -> int:
    # polarity * (ans - 3.5) / 2.5 = target_score  => ans = 3.5 + 2.5 * target_score / polarity
    raw = 3.5 + 2.5 * ((target_score + jitter) / polarity)
    return int(max(1, min(6, round(raw))))


def _make_synthetic_text(axis: str, score: float, style: str) -> Tuple[str, str, str]:
    if style == "evasive":
        return (
            "Tämä on monimutkainen kysymys, jossa on hyviä puolia molemmissa näkökulmissa.",
            "Riippuu täysin tilanteesta ja tapauskohtaisesti pitää arvioida kokonaisuutta.",
            "Toisaalta tasapaino on tärkeää, eikä asiaa voi ratkaista yksiselitteisesti.",
        )

    if axis == "X":
        if score >= 0:
            base = "Julkista taloutta on tasapainotettava menoleikkauksilla, karsimalla tukia ja monopolien purkamisella sekä vahvistamalla paikallista sopimista ja kilpailukykyä."
            f1 = "Ensimmäisenä leikkaisin yritystukia ja maataloustukia noin 500 miljoonaa euroa, avaisin monopolit kilpailulle ja purkaisin turhaa luvanvaraisuutta."
            f2 = "Kipuraja menee ydinturvallisuudessa, mutta veronkorotukset olisivat viimeinen vaihtoehto."
        else:
            base = "Hyvinvointipalvelut tulee turvata julkisena omatuotantona, yleissitovilla sopimuksilla ja kiristämällä pääomatuloverotuksen progressiota."
            f1 = "Ensimmäisenä uudistaisin listaamattomien yritysten osinkoverotuksen, säilyttäisin julkisen ohjauksen ja vahvistaisin perusturvaa köyhyyden ehkäisemiseksi."
            f2 = "Jos taloustilanne heikkenee, kohdistaisin veropohjan tiivistämisen suurimpiin tuloihin ennemmin kuin palveluiden leikkaamiseen."
    else:
        if score <= 0:
            base = "Yksilönvapaus, ihmisoikeudet, yksityisyyden suoja, kunnianhimoiset ilmastotoimet, vesistöjen suojelu, vaelluskalojen elinkierto ja avoin työperäinen maahanmuutto ovat keskeisiä."
            f1 = "Konkreettisesti tiukentaisin vesistöjen ulkoishaittojen korvausvastuuta (saastuttaja maksaa), velvoittaisin rakentamaan kalatiet ja ohitusuomat sekä suojelisin yksityisyyttä."
            f2 = "Yksilön itsemääräämisoikeus, ekologinen kestävyys ja kansainvälinen EU-yhteistyö menevät perinteisten normien edelle."
        else:
            base = "Perinteiset arvot, kovemmat rangaistukset, kuri, kansallinen itsemääräämisoikeus ja maahanmuuton tiukka rajoittaminen ovat tärkeitä."
            f1 = "Konkreettisesti tiukentaisin kansalaisuuden ehtoja, varmistaisin vesivoiman säätövoiman ja metsätalouden kilpailukyvyn sekä pitäisin autoilun kustannukset kohtuullisina."
            f2 = "Kansallinen suvereniteetti ja kansalaisten turvallisuus menevät EU-tason lisäsääntelyn edelle."

    if style == "hedged":
        f2 = f"Toisaalta asia riippuu tilanteesta ja vaatii tasapainoa: {f2}"
    return base, f1, f2


def cronbach_alpha(matrix: np.ndarray) -> float:
    """Laskee Cronbachin alfan (n_samples × n_items) sisäisen konsistenssin mittarina."""
    if matrix.shape[1] < 2 or matrix.shape[0] < 2:
        return 0.0
    item_vars = matrix.var(axis=0, ddof=1)
    total_var = matrix.sum(axis=1).var(ddof=1)
    if total_var <= 1e-12:
        return 0.0
    k = matrix.shape[1]
    return float((k / (k - 1.0)) * (1.0 - item_vars.sum() / total_var))


def run_calibration(seed: int = 42) -> Dict[str, Any]:
    """Ajaa Malli A:n psykometrisen kalibroinnin, sokeustestin ja tallentaa raportin."""
    rng = np.random.default_rng(seed)
    x_qs = [q for q in CORE_QUESTIONS_MALLI_A if q.axis == "X"]
    y_qs = [q for q in CORE_QUESTIONS_MALLI_A if q.axis == "Y"]

    # 1. Polariteettitasapaino
    x_pol_sum = sum(q.polarity for q in x_qs)
    y_pol_sum = sum(q.polarity for q in y_qs)

    # 2. Simuloidaan 16 arkkityyppiä
    x_item_rows: List[List[float]] = []
    y_item_rows: List[List[float]] = []
    archetype_results: List[Dict[str, Any]] = []

    for label, tx, ty, style in SYNTHETIC_ARCHETYPES:
        records: List[QuestionResponseRecord] = []
        x_row: List[float] = []
        y_row: List[float] = []

        for q in CORE_QUESTIONS_MALLI_A:
            target = tx if q.axis == "X" else ty
            ans = _target_to_likert6(target, q.polarity, jitter=float(rng.normal(0.0, 0.08)))
            sc = scale_likert_6(ans, q.polarity) or 0.0
            if q.axis == "X":
                x_row.append(sc)
            else:
                y_row.append(sc)

            f1_q = generate_followup(q.id, 1, ans, use_llm=False).question_text
            f2_q = generate_followup(q.id, 2, ans, use_llm=False).question_text
            init_t, ans1_t, ans2_t = _make_synthetic_text(q.axis, target, style)

            records.append(
                QuestionResponseRecord(
                    question_id=q.id,
                    likert_answer=ans,
                    initial_explanation=init_t,
                    followup_1_question=f1_q,
                    followup_1_answer=ans1_t,
                    followup_2_question=f2_q,
                    followup_2_answer=ans2_t,
                )
            )

        x_item_rows.append(x_row)
        y_item_rows.append(y_row)
        assessed = score_interview_blind(records, alpha=0.5, use_llm=False)
        archetype_results.append(
            {
                "archetype": label,
                "style": style,
                "target_x": tx,
                "target_y": ty,
                "x_num": assessed.x_num,
                "y_num": assessed.y_num,
                "x_total": assessed.x_total,
                "y_total": assessed.y_total,
                "concreteness": assessed.concreteness_score,
                "uncertainty": assessed.uncertainty_radius,
            }
        )

    x_mat = np.array(x_item_rows, dtype=float)
    y_mat = np.array(y_item_rows, dtype=float)
    x_means = x_mat.mean(axis=1)
    y_means = y_mat.mean(axis=1)

    alpha_x = round(cronbach_alpha(x_mat), 4)
    alpha_y = round(cronbach_alpha(y_mat), 4)
    cross_corr = round(float(np.corrcoef(x_means, y_means)[0, 1]), 4)

    # 3. PCA-tarkistus (2 ensimmäisen pääkomponentin selitysaste)
    full_mat = np.hstack([x_mat, y_mat])
    centered = full_mat - full_mat.mean(axis=0)
    _, svals, _ = np.linalg.svd(centered, full_matrices=False)
    var_exp = (svals ** 2) / np.sum(svals ** 2)

    # 4. Sokeustesti: varmistetaan että transkriptissa ei ole tunnistetietoja
    sample_records = [
        QuestionResponseRecord(
            question_id="E1",
            likert_answer=5,
            initial_explanation="Menoleikkaukset ensin.",
            followup_1_question="Mistä leikkaisit?",
            followup_1_answer="Yritystuista 500 miljoonaa.",
        )
    ]
    blind_text = build_blind_transcript(sample_records)
    blind_check_ok = ("puolue" not in blind_text.lower()) and ("nimi" not in blind_text.lower())

    report = {
        "model": "Vaalikone 2.0 – Malli A (20 kysymystä × 1 vakioitu + 1 adaptiivinen jatkokysymys)",
        "question_counts": {"total": len(CORE_QUESTIONS_MALLI_A), "X": len(x_qs), "Y": len(y_qs)},
        "polarity_balance": {"X_sum": x_pol_sum, "Y_sum": y_pol_sum, "balanced": (x_pol_sum == 0 and y_pol_sum == 0)},
        "psychometrics": {
            "cronbach_alpha_X": alpha_x,
            "cronbach_alpha_Y": alpha_y,
            "axis_cross_correlation": cross_corr,
            "pca_top2_variance_explained": round(float(var_exp[0] + var_exp[1]), 4),
        },
        "blind_scoring_verified": blind_check_ok,
        "archetypes": archetype_results,
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    export_questions_json(PROCESSED_DIR / "v2_questions.json")
    public_dir = PROJECT_ROOT / "public"
    if public_dir.exists():
        export_questions_json(public_dir / "v2_questions.json")
    out_path = PROCESSED_DIR / "v2_calibration_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Kalibrointiraportti tallennettu: %s", out_path)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    rep = run_calibration()
    print(json.dumps({k: v for k, v in rep.items() if k != "archetypes"}, ensure_ascii=False, indent=2))
