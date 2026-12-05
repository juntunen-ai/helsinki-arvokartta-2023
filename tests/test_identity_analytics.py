"""Yksikkö- ja eheystestit Identiteetti vs. Argumentaatio -analyysille (Taso 1)."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

export_id_mod = importlib.import_module("src.08_export_identity")


def test_export_identity_data_integrity_and_bounds():
    """Varmistaa että public/data_identity.json sisältää kaikki 5 ulottuvuutta ja arkkityypit rajoissaan [0, 100]."""
    out_path: Path = export_id_mod.export_identity_data()
    assert out_path.exists()
    data = json.loads(out_path.read_text(encoding="utf-8"))

    expected_dims = {
        "premise_depth",
        "template_conformity",
        "party_lockin",
        "affective_framing",
        "absolutism",
    }
    assert set(data["dimensions"].keys()) == expected_dims
    cands = data["candidates"]
    assert len(cands) >= 260

    for dim in expected_dims:
        vals = [c["dims"][dim] for c in cands]
        assert all(0.0 <= v <= 100.0 for v in vals)
        assert (max(vals) - min(vals)) >= 30.0, f"Dimension {dim} lacks discriminatory range"

    archetypes = {c["archetype"] for c in cands}
    assert len(archetypes) == 4
    for c in cands:
        assert 0.0 <= c["rational_axis"] <= 100.0
        assert 0.0 <= c["identity_axis"] <= 100.0
