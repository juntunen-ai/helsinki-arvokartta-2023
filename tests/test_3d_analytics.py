"""Yksikkö- ja eheystestit 3D-haaran 4D-koordinaateille, 3D PCA/tekstiupotuksille ja 30D-lähinaapureille."""

from __future__ import annotations

import json

from src.vaalikone_v2.questions import CORE_QUESTIONS_MALLI_A  # noqa: F401
from pathlib import Path
import importlib


export_3d_mod = importlib.import_module("src.07_export_3d")


def test_export_3d_data_integrity_and_bounds():
    """Varmistaa että public/data_3d.json sisältää 4D-ulottuvuudet, 3D PCA/tekstiupotukset ja 30D-naapurit."""
    out_path: Path = export_3d_mod.export_3d_data()
    assert out_path.exists()
    data = json.loads(out_path.read_text(encoding="utf-8"))

    assert set(data["dimensions"].keys()) == {"econ", "cultural", "globalism", "urban_rural", "ecology"}
    cands = data["candidates"]
    assert len(cands) >= 260
    assert data["meta"]["raw_question_count"] == 30
    assert sum(data["meta"]["pca_variance_explained"]) > 0.50
    assert data["meta"]["text_embedded_candidates"] > 150

    by_id = {c["id"]: c for c in cands}

    for dim in ("econ", "cultural", "globalism", "urban_rural", "ecology"):
        vals = [c["dims"][dim] for c in cands]
        assert all(-1.0 <= v <= 1.0 for v in vals)
        assert (max(vals) - min(vals)) > 1.0, f"Dimension {dim} lacks ideological spread"

    for c in cands:
        assert len(c["pca3d"]) == 3
        assert all(-1.0 <= v <= 1.0 for v in c["pca3d"])
        if c["text3d"] is not None:
            assert len(c["text3d"]) == 3
            assert all(-1.0 <= v <= 1.0 for v in c["text3d"])

        # True 30D nearest & farthest neighbors
        assert len(c["nn_all"]) == 5
        assert len(c["nn_cross"]) == 3
        assert len(c["nn_far"]) == 5
        for nid, sim_pct, cos_val in c["nn_all"]:
            assert nid != c["id"]
            assert nid in by_id
            assert 0.0 <= sim_pct <= 100.0
            assert -1.0 <= cos_val <= 1.0
        for nid, sim_pct, cos_val in c["nn_cross"]:
            assert nid != c["id"]
            assert by_id[nid]["party"] != c["party"]
            assert 0.0 <= sim_pct <= 100.0
        for nid, sim_pct, cos_val in c["nn_far"]:
            assert nid != c["id"]
            assert nid in by_id
            assert 0.0 <= sim_pct <= 100.0
        assert c["nn_far"][0][1] <= c["nn_all"][0][1]

    # Varmistetaan eksplisiittisten akseleiden +1-suunnat (+1 Oikeisto, +1 Progressiivinen, +1 Globalisti, +1 Urbaani, +1 Ekologinen)
    harri = by_id[2027001]
    assert harri["dims"]["econ"] > 0.80
    assert harri["dims"]["cultural"] > 0.70
    assert harri["dims"]["globalism"] > 0.60
    assert harri["dims"]["urban_rural"] > 0.80
    assert harri["dims"]["ecology"] > 0.70
