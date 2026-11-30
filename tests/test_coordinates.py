"""Yksikkötestit poliittisen koordinaatiston skaalaukselle ja reunaehdoille ([-1.0, 1.0])."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COORD_PATH = PROJECT_ROOT / "src" / "04_coordinates.py"

spec = importlib.util.spec_from_file_location("coordinates_mod", COORD_PATH)
coords = importlib.util.module_from_spec(spec)
assert spec is not None and spec.loader is not None
sys.modules[spec.name] = coords
spec.loader.exec_module(coords)


def test_scale_likert_answer_bounds_and_polarity():
    """Likert-muunnoksen s_i = polariteetti_i * ((vastaus_i - 3) / 2) tulee pysyä välillä [-1.0, 1.0]."""
    assert coords.scale_likert_answer(1, +1) == -1.0
    assert coords.scale_likert_answer(2, +1) == -0.5
    assert coords.scale_likert_answer(3, +1) == 0.0
    assert coords.scale_likert_answer(4, +1) == +0.5
    assert coords.scale_likert_answer(5, +1) == +1.0

    # Käänteinen polariteetti (-1)
    assert coords.scale_likert_answer(1, -1) == +1.0
    assert coords.scale_likert_answer(5, -1) == -1.0
    assert coords.scale_likert_answer(3, -1) == 0.0

    # Virheelliset / ohitetut arvot
    assert coords.scale_likert_answer(None, +1) is None
    assert coords.scale_likert_answer(0, +1) is None
    assert coords.scale_likert_answer(6, +1) is None


def test_normalize_answers_dict_and_list_formats():
    """Varmistaa että sekä sanakirja- että listamuotoinen `answers`-rakenne tuottavat saman tuloksen."""
    dict_answers = {
        "1": {"answer": 5, "explanation_fi": "Menoja on sopeutettava."},
        "9": {"answer": 5, "explanation_fi": "Kolmas sukupuoli kuuluu nykyaikaan."},
        "26": {"answer": 1, "explanation_fi": None},
    }
    list_answers = [
        {"question_id": 1, "answer": 5, "explanation": "Menoja on sopeutettava."},
        {"questionId": "9", "value": 5, "comment": "Kolmas sukupuoli kuuluu nykyaikaan."},
        {"id": 26, "answer": 1, "explanation": ""},
    ]

    norm_d = coords.normalize_answers(dict_answers)
    norm_l = coords.normalize_answers(list_answers)

    assert norm_d == norm_l
    assert coords.count_open_explanations(dict_answers) == 2
    assert coords.count_open_explanations(list_answers) == 2

    x_d, y_d, _, _ = coords.compute_numerical_coordinates(dict_answers)
    x_l, y_l, _, _ = coords.compute_numerical_coordinates(list_answers)
    assert x_d == pytest.approx(x_l)
    assert y_d == pytest.approx(y_l)
    assert -1.0 <= x_d <= 1.0
    assert -1.0 <= y_d <= 1.0


def test_extreme_coordinates_always_within_minus_one_to_one():
    """Ääriarvoilla kaikkien koordinaattien on pysyttävä välillä [-1.0, 1.0]."""
    all_fives = {str(qid): {"answer": 5, "explanation_fi": "Testi"} for qid in coords.DEFAULT_QUESTION_MAPPINGS}
    all_ones = {str(qid): {"answer": 1, "explanation_fi": "Testi"} for qid in coords.DEFAULT_QUESTION_MAPPINGS}

    for sample in (all_fives, all_ones):
        x_num, y_num, x_cnt, y_cnt = coords.compute_numerical_coordinates(sample)
        assert x_cnt > 0 and y_cnt > 0
        assert -1.0 <= x_num <= 1.0
        assert -1.0 <= y_num <= 1.0

    # Myös yli asteikon menevät syötteet clampataan [-1.0, 1.0]
    x_tot, y_tot = coords.compute_hybrid_coordinates(
        x_num=1.5, y_num=-1.5, x_qual=2.0, y_qual=-2.0, has_explanations=True, alpha=0.6
    )
    assert x_tot == 1.0
    assert y_tot == -1.0


def test_missing_explanations_fallback_to_numerical():
    """Jos ehdokas ei ole kirjoittanut yhtään avointa perustelua, X_total = X_num ja Y_total = Y_num."""
    no_expl_answers = {
        "1": {"answer": 4, "explanation_fi": None},
        "9": {"answer": 2, "explanation_fi": "   "},
    }
    assert coords.count_open_explanations(no_expl_answers) == 0

    x_num, y_num, _, _ = coords.compute_numerical_coordinates(no_expl_answers)
    x_tot, y_tot = coords.compute_hybrid_coordinates(
        x_num=x_num,
        y_num=y_num,
        x_qual=-0.9,  # Pitäisi ohittaa, koska has_explanations=False
        y_qual=0.9,
        has_explanations=False,
        alpha=0.6,
    )
    assert x_tot == pytest.approx(x_num)
    assert y_tot == pytest.approx(y_num)


def test_processed_helsinki_parquet_integrity():
    """Varmistaa lopullisen Parquet-aineiston koordinaattirajat [-1.0, 1.0] ja puuttuvien perusteluiden käsittelyn."""
    import pandas as pd

    parquet_path = PROJECT_ROOT / "data" / "processed" / "helsinki_analyzed.parquet"
    if not parquet_path.exists():
        pytest.skip("helsinki_analyzed.parquet ei ole vielä generoitu.")

    df = pd.read_parquet(parquet_path)
    assert len(df) > 0

    for col in ("x_num", "y_num", "x_qual", "y_qual", "x_total", "y_total"):
        assert df[col].between(-1.0, 1.0).all(), f"Sarake {col} sisältää arvoja välin [-1.0, 1.0] ulkopuolella!"

    no_expl = df[~df["has_explanations"]]
    assert len(no_expl) > 0
    for _, row in no_expl.iterrows():
        assert row["x_total"] == pytest.approx(row["x_num"])
        assert row["y_total"] == pytest.approx(row["y_num"])
        assert "Ei sanallisia perusteluita" in row["missing_explanations_badge"]

