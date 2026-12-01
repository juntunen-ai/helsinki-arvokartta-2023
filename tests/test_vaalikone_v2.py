"""Yksikkö- ja kalibrointitestit Vaalikone 2.0 (Malli A) -moottorille."""

from __future__ import annotations

import pytest

from src.vaalikone_v2.calibration import run_calibration
from src.vaalikone_v2.interviewer import QuestionResponseRecord, generate_followup
from src.vaalikone_v2.questions import CORE_QUESTIONS_MALLI_A, compute_numerical_v2, scale_likert_6
from src.vaalikone_v2.scorer import build_blind_transcript, score_interview_blind


def test_malli_a_question_bank_is_balanced_and_orthogonal():
    """Malli A:ssa on 10 X- ja 10 Y-kysymystä (yht. 20) täsmälleen 50/50 polariteettitasapainolla."""
    x_qs = [q for q in CORE_QUESTIONS_MALLI_A if q.axis == "X"]
    y_qs = [q for q in CORE_QUESTIONS_MALLI_A if q.axis == "Y"]
    assert len(x_qs) == 10
    assert len(y_qs) == 10
    assert sum(q.polarity for q in x_qs) == 0
    assert sum(q.polarity for q in y_qs) == 0
    assert len({q.id for q in CORE_QUESTIONS_MALLI_A}) == 20
    for q in CORE_QUESTIONS_MALLI_A:
        assert len(q.fallback_followup_1) >= 20
        assert len(q.fallback_followup_2) >= 20


def test_waterways_and_core_duties_questions_present_with_followups():
    """Kysymyspankissa on vesistö- ja vaelluskalavesistökysymykset sekä valtion roolin ja ydintehtävien resurssikysymys."""
    by_id = {q.id: q for q in CORE_QUESTIONS_MALLI_A}
    assert "V2" in by_id and "V3" in by_id and "E7" in by_id
    assert "vesistö" in by_id["V2"].statement.lower()
    assert "vaelluskala" in by_id["V3"].statement.lower()
    assert "ydintehtäv" in by_id["E7"].statement.lower()
    assert "työntekijä" in by_id["E7"].statement.lower()
    for qid in ("E7", "V2", "V3"):
        f1 = generate_followup(qid, 1, 5, "Resurssit on kohdennettava oikein.", use_llm=False)
        f2 = generate_followup(qid, 2, 5, "Resurssit on kohdennettava oikein.", f1.question_text, "Konkreettinen rajaus.", use_llm=False)
        assert f1.step == 1 and f1.source == "standardized" and len(f1.question_text) >= 20
        assert f2.step == 2 and len(f2.question_text) >= 20


def test_scale_likert_6_bounds_and_symmetry():
    """6-portaisen asteikon tulee skaalautua symmetrisesti välille [-1.0, +1.0] ilman 0.0-pakotietä."""
    assert scale_likert_6(1, +1) == -1.0
    assert scale_likert_6(2, +1) == -0.6
    assert scale_likert_6(3, +1) == -0.2
    assert scale_likert_6(4, +1) == +0.2
    assert scale_likert_6(5, +1) == +0.6
    assert scale_likert_6(6, +1) == +1.0

    # Käänteinen polariteetti
    assert scale_likert_6(1, -1) == +1.0
    assert scale_likert_6(6, -1) == -1.0

    # Virheelliset arvot
    assert scale_likert_6(0, +1) is None
    assert scale_likert_6(7, +1) is None
    assert scale_likert_6(None, +1) is None


def test_followup_1_is_strictly_identical_for_all_respondents():
    """Jatkokysymys 1 on täsmälleen sama vakioitu kysymys kaikille vastaajille kannasta ja perustelusta riippumatta."""
    for q in CORE_QUESTIONS_MALLI_A:
        f1_a = generate_followup(q.id, step=1, likert_answer=1, initial_explanation="Täysin eri mieltä, julkinen ensin.", use_llm=True)
        f1_b = generate_followup(q.id, step=1, likert_answer=6, initial_explanation="Täysin samaa mieltä, markkinat ensin.", use_llm=True)
        assert f1_a.source == "standardized"
        assert f1_b.source == "standardized"
        assert f1_a.question_text == f1_b.question_text == q.fallback_followup_1


def test_followup_generation_returns_valid_two_step_structure():
    """Hybridi 2-vaiheinen jatkokysymysrakenne: 1 = vakioitu (mechanism_tradeoff), 2 = adaptiivinen (steelman_stress_test)."""
    f1 = generate_followup("E1", step=1, likert_answer=5, initial_explanation="Menoja on karsittava.", use_llm=True)
    f2 = generate_followup(
        "E1",
        step=2,
        likert_answer=5,
        initial_explanation="Menoja on karsittava.",
        followup_1_question=f1.question_text,
        followup_1_answer="Karsisin yritystukia 500 miljoonaa.",
        use_llm=False,
    )
    assert f1.step == 1 and f1.followup_type == "mechanism_tradeoff" and f1.source == "standardized"
    assert f2.step == 2 and f2.followup_type == "steelman_stress_test"
    assert len(f1.question_text) >= 15 and len(f2.question_text) >= 15


def test_blind_scoring_contains_no_pii_and_is_party_invariant():
    """Sokea transkripti ei sisällä puolue-/nimitietoja, ja identtiset vastaukset antavat täsmälleen saman tuloksen."""
    records = [
        QuestionResponseRecord(
            question_id="E1",
            likert_answer=6,
            initial_explanation="Julkista taloutta tasapainotetaan menoleikkauksilla, ei veronkorotuksilla.",
            followup_1_question="Mistä leikkaisit?",
            followup_1_answer="Ensimmäisenä karsisin yritystukia 500 miljoonaa euroa ja hallinnon päällekkäisyyksiä.",
            followup_2_question="Mikä on kipuraja?",
            followup_2_answer="Kipuraja menee poliisissa ja perusopetuksessa.",
        ),
        QuestionResponseRecord(
            question_id="V1",
            likert_answer=5,
            initial_explanation="Ilmastotoimet ja hiilinielut ovat välttämättömiä.",
            followup_1_question="Millä keinolla?",
            followup_1_answer="Markkinaehtoisella päästöhinnoittelulla ja luonnonsuojelulla.",
            followup_2_question="Entä kustannukset?",
            followup_2_answer="Päästöjen hinta ohjaa investoinnit puhtaaseen teknologiaan.",
        ),
    ]
    transcript = build_blind_transcript(records)
    for forbidden in ("Kokoomus", "SDP", "Vihreät", "Perussuomalaiset", "Vasemmistoliitto", "Liberaalipuolue"):
        assert forbidden.lower() not in transcript.lower()

    res_a = score_interview_blind(records, alpha=0.5, use_llm=False)
    res_b = score_interview_blind(records, alpha=0.5, use_llm=False)
    assert res_a.x_total == pytest.approx(res_b.x_total)
    assert res_a.y_total == pytest.approx(res_b.y_total)
    assert res_a.x_total > 0.5  # Oikeisto
    assert res_a.y_total < -0.3  # Liberaali/vihreä


def test_evasive_answers_produce_lower_concreteness_and_higher_uncertainty():
    """Välttelevä vastaaja saa matalamman konkretiapisteen ja suuremman epävarmuussäteen kuin konkreettinen."""
    concrete = [
        QuestionResponseRecord(
            question_id="E1",
            likert_answer=6,
            initial_explanation="Menoleikkaukset ensin, veronkevennyksiä työhön ja kilpailukykyyn.",
            followup_1_question="Mistä?",
            followup_1_answer="Ensimmäisenä 500 miljoonaa euroa yritystuista ja ansiosidonnaisen porrastus.",
            followup_2_question="Kipuraja?",
            followup_2_answer="Kipuraja on koulutus ja sisäinen turvallisuus, veropohja pidetään vakaana.",
        )
    ]
    evasive = [
        QuestionResponseRecord(
            question_id="E1",
            likert_answer=6,
            initial_explanation="Toisaalta molempia tarvitaan.",
            followup_1_question="Mistä?",
            followup_1_answer="Riippuu tilanteesta ja tapauskohtaisesti arvioidaan.",
            followup_2_question="Kipuraja?",
            followup_2_answer="Ei yksiselitteistä rajaa, tasapaino on tärkeää.",
        )
    ]
    res_c = score_interview_blind(concrete, use_llm=False)
    res_e = score_interview_blind(evasive, use_llm=False)
    assert res_c.concreteness_score > res_e.concreteness_score
    assert res_e.uncertainty_radius > res_c.uncertainty_radius


def test_calibration_psychometrics_pass_thresholds():
    """Kalibrointisimulaatio vahvistaa korkean sisäisen konsistenssin (Cronbachin α > 0.9) ja akselien puhtauden."""
    report = run_calibration(seed=42)
    assert report["polarity_balance"]["balanced"] is True
    assert report["blind_scoring_verified"] is True
    assert report["psychometrics"]["cronbach_alpha_X"] > 0.90
    assert report["psychometrics"]["cronbach_alpha_Y"] > 0.90
    assert abs(report["psychometrics"]["axis_cross_correlation"]) < 0.30
    assert report["psychometrics"]["pca_top2_variance_explained"] > 0.85
