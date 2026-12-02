"""Vaihe 7 (3D-haara): 5-ulotteinen eksplisiittinen hajotelma, 3D PCA- ja tekstiupotukset
sekä aito 30-ulotteinen lähinaapurihaku Helsingin 2023 eduskuntavaaliehdokkaille.

Eksplisiittiset 5 ulottuvuutta välillä [-1.0, +1.0]:
1. econ         : Talous                   (-1.0 Uudelleenjako / Vasemmisto ... +1.0 Markkinat / Oikeisto)
2. cultural     : Arvot & Kulttuuri        (-1.0 Perinteinen / Konservatiivi ... +1.0 Progressiivinen / Liberaali)
3. globalism    : Globalismi               (-1.0 Nationalismi / Suvereniteetti ... +1.0 Globalismi / Kansainvälinen)
4. urban_rural  : Maaseutu vs. Kaupunki    (-1.0 Maaseutu / Alueellinen      ... +1.0 Urbaani / Metropoli)
5. ecology      : Ekologia & Luonto        (-1.0 Resurssikäyttö / Kasvu      ... +1.0 Ekologinen / Luonnonsuojelu)

Vie kompaktin tiedoston `public/data_3d.json` 3D-selainta varten.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CUSTOM_PATH = PROJECT_ROOT / "data" / "custom_candidates.json"
PUBLIC_DIR = PROJECT_ROOT / "public"
OUT_JSON = PUBLIC_DIR / "data_3d.json"

MAJOR_PARTIES_ORDER = ["KOK", "VIHR", "SDP", "VAS", "PS", "RKP", "KESK", "KD", "LIIK", "LIB"]

DIMENSION_META: Dict[str, Dict[str, str]] = {
    "econ": {
        "key": "econ",
        "label": "Talous (Economic)",
        "short": "Talous",
        "neg_label": "Uudelleenjako / Vasemmisto (-1)",
        "pos_label": "Markkinat / Oikeisto (+1)",
        "axis_title": "◄ Vasemmisto (-1) · TALOUS · Oikeisto (+1) ►",
    },
    "cultural": {
        "key": "cultural",
        "label": "Arvot & Kulttuuri (Social/Cultural)",
        "short": "Kulttuuri",
        "neg_label": "Perinteinen / Konservatiivi (-1)",
        "pos_label": "Progressiivinen / Liberaali (+1)",
        "axis_title": "◄ Perinteinen (-1) · KULTTUURI · Progressiivinen (+1) ►",
    },
    "globalism": {
        "key": "globalism",
        "label": "Suvereniteetti vs. Globalismi",
        "short": "Globalismi",
        "neg_label": "Nationalismi / Suvereniteetti (-1)",
        "pos_label": "Globalismi / Kansainvälinen (+1)",
        "axis_title": "◄ Nationalismi (-1) · GLOBALISMI · Globalismi (+1) ►",
    },
    "urban_rural": {
        "key": "urban_rural",
        "label": "Maaseutu vs. Kaupunki (Rural/Urban)",
        "short": "Kaupunki/Maaseutu",
        "neg_label": "Maaseutu / Alueellinen (-1)",
        "pos_label": "Urbaani / Metropoli (+1)",
        "axis_title": "◄ Maaseutu (-1) · KAUPUNKI / MAASEUTU · Urbaani (+1) ►",
    },
    "ecology": {
        "key": "ecology",
        "label": "Ekologia & Luonto (Ecology)",
        "short": "Ekologia",
        "neg_label": "Resurssikäyttö / Kasvu (-1)",
        "pos_label": "Ekologinen / Luonnonsuojelu (+1)",
        "axis_title": "◄ Resurssikäyttö (-1) · EKOLOGIA · Luonnonsuojelu (+1) ►",
    },
}


@dataclass(frozen=True)
class DimQuestionRule:
    qid: int
    dim: str
    polarity: int  # +1 tai -1
    weight: float


# Eksplisiittinen 5D-luokittelu Ylen 2023 Helsingin eduskuntavaalikoneen 30 kysymykselle:
# Jokainen ulottuvuus on erotettu puhtaasti omaksi akselikseen ilman päällekkäistä keskiarvoistusta.
FIVE_DIM_RULES: List[DimQuestionRule] = [
    # 1. Economic (-1 Redistribution/State ... +1 Market/Spending cuts)
    DimQuestionRule(1, "econ", +1, 1.6),   # Menoleikkaukset ennen veronkorotuksia
    DimQuestionRule(2, "econ", -1, 1.5),   # Lisävelka mieluummin kuin palveluiden leikkaus
    DimQuestionRule(3, "econ", -1, 1.5),   # Pääomatuloverotuksen kiristäminen
    DimQuestionRule(5, "econ", +1, 1.4),   # Ansiosidonnaisen työttömyysturvan lyhentäminen
    DimQuestionRule(6, "econ", +1, 1.4),   # Liian helppo elää tukien varassa
    DimQuestionRule(45, "econ", -1, 1.0),  # Maksuton terapia alle 30-vuotiaille
    DimQuestionRule(46, "econ", +1, 1.3),  # Lukukausimaksut korkeakouluihin
    DimQuestionRule(48, "econ", -1, 1.1),  # Takuueläkkeen korottaminen
    # 2. Social/Cultural (-1 Traditional/Conservative ... +1 Progressive/Liberal)
    DimQuestionRule(8, "cultural", +1, 1.6),   # Kannabiksen laillistaminen
    DimQuestionRule(9, "cultural", +1, 1.7),   # Kolmas virallinen sukupuoli
    DimQuestionRule(12, "cultural", -1, 1.6),  # Ei huumeiden käyttöhuoneita
    DimQuestionRule(18, "cultural", -1, 1.3),  # Turkistarhauksen salliminen
    # 3. Nationalism/Globalism (-1 Sovereign/Nationalist ... +1 Internationalist/Globalist)
    DimQuestionRule(26, "globalism", -1, 1.7),  # Vähemmän kiintiöpakolaisia
    DimQuestionRule(27, "globalism", +1, 1.5),  # Työperäinen maahanmuutto tarpeen
    DimQuestionRule(28, "globalism", +1, 1.4),  # Vapaus palkata EU:n ulkopuolelta ilman saatavuusharkintaa
    DimQuestionRule(34, "globalism", -1, 0.9),  # Kiina-riippuvuudesta eroon
    DimQuestionRule(36, "globalism", -1, 0.9),  # Ahvenanmaan demilitarisoinnista luopuminen
    DimQuestionRule(40, "globalism", -1, 1.1),  # Ruotsin kieli vapaaehtoiseksi
    DimQuestionRule(91, "globalism", +1, 1.3),  # Jousto kielivaatimuksista sote-työvoiman saamiseksi
    # 4. Rural/Urban (-1 Rural/Car/Dispersed ... +1 Urban/Metropolitan)
    DimQuestionRule(16, "urban_rural", +1, 1.8),  # Hyväksyttävää vähemmän julkisia palveluja syrjäseuduilla
    DimQuestionRule(90, "urban_rural", +1, 1.7),  # Helsingin seudun ruuhkamaksut
    DimQuestionRule(15, "urban_rural", -1, 1.4),  # Bensan ja dieselin verotuksen alentaminen
    DimQuestionRule(89, "urban_rural", +1, 1.1),  # Helsingin itsenäinen sote- ja pelastustuotanto
    # 5. Ecology & Nature (-1 Resource-use / Growth ... +1 Ecological / Conservation)
    DimQuestionRule(11, "ecology", +1, 1.4),  # Lihantuotannon tukien vähentäminen ilmastosyistä
    DimQuestionRule(21, "ecology", +1, 1.6),  # Metsähakkuiden rajoittaminen hiilinielujen kasvattamiseksi
    DimQuestionRule(22, "ecology", +1, 1.3),  # Valtion ympäristöohjaus kulutuksen vähentämiseksi
    DimQuestionRule(23, "ecology", +1, 1.6),  # Kaikkien luonnontilaisten metsien suojelu
    DimQuestionRule(24, "ecology", +1, 1.7),  # Ilmastonmuutoksen edelläkävijyys
]

FOUR_DIM_RULES = FIVE_DIM_RULES  # Taaksepäin yhteensopiva alias

FI_STOPWORDS = {
    "että", "jotta", "koska", "kun", "jos", "vaikka", "mutta", "sekä", "tai", "myös",
    "kuin", "niin", "oli", "ole", "ovat", "ollut", "olisi", "voidaan", "voi", "pitää",
    "tulee", "tulla", "pitäisi", "on", "ei", "en", "et", "emme", "eivät", "ja", "se",
    "sen", "sitä", "siinä", "sillä", "tämä", "tätä", "tässä", "nämä", "ne", "niiden",
    "hän", "he", "me", "meidän", "minun", "mielestäni", "suomi", "suomen", "suomessa",
    "joka", "jotka", "jonka", "jossa", "joita", "joissa", "kuitenkin", "esimerkiksi",
    "vielä", "nyt", "aina", "hyvin", "paljon", "enemmän", "vähemmän", "kaikki", "kaikkien",
}


def _clamp(val: float, lo: float = -1.0, hi: float = 1.0) -> float:
    if val is None or math.isnan(val) or math.isinf(val):
        return 0.0
    return float(max(lo, min(hi, round(float(val), 4))))


def _extract_answers_map(cand: Dict[str, Any]) -> Tuple[Dict[int, float], str]:
    """Palauttaa {qid: likert_1_to_5} ja yhdistetyn perustelutekstin."""
    ans_map: Dict[int, float] = {}
    texts: List[str] = []
    raw_answers = cand.get("answers") or {}
    if isinstance(raw_answers, dict):
        for k, v in raw_answers.items():
            try:
                qid = int(k)
            except (TypeError, ValueError):
                continue
            if isinstance(v, dict):
                a = v.get("answer")
                expl = v.get("explanation_fi") or v.get("explanation") or ""
            else:
                a = v
                expl = ""
            if a is not None:
                try:
                    fv = float(a)
                    if 1.0 <= fv <= 5.0:
                        ans_map[qid] = fv
                except (TypeError, ValueError):
                    pass
            if isinstance(expl, str) and expl.strip():
                texts.append(expl.strip())
    return ans_map, " ".join(texts)


def compute_4d_explicit_scores(ans_map: Dict[int, float]) -> Dict[str, float]:
    """Laskee ehdokkaan 4 eksplisiittistä koordinaattia (econ, cultural, globalism, urban_rural)."""
    sums: Dict[str, float] = {d: 0.0 for d in DIMENSION_META}
    weights: Dict[str, float] = {d: 0.0 for d in DIMENSION_META}

    for rule in FOUR_DIM_RULES:
        raw = ans_map.get(rule.qid)
        if raw is None:
            continue
        scaled = rule.polarity * ((raw - 3.0) / 2.0)
        sums[rule.dim] += scaled * rule.weight
        weights[rule.dim] += rule.weight

    return {
        dim: _clamp(sums[dim] / weights[dim]) if weights[dim] > 0 else 0.0
        for dim in DIMENSION_META
    }


def _scale_svd_coords(coords: np.ndarray) -> np.ndarray:
    """Skaalaa 3D-koordinaatit siististi välille [-1, +1] 98. persentiilin mukaan (ei yksittäisten äärimmäisten litistämistä)."""
    out = np.zeros_like(coords, dtype=float)
    for col in range(coords.shape[1]):
        v = coords[:, col]
        scale = float(np.percentile(np.abs(v), 98)) if len(v) else 1.0
        if scale < 1e-8:
            scale = float(np.max(np.abs(v))) or 1.0
        out[:, col] = np.clip(v / scale, -1.0, 1.0)
    return out


def compute_pca_3d(answer_matrix: np.ndarray) -> Tuple[np.ndarray, List[float]]:
    """Laskee 30 kysymyksen raakamatriisista 3D PCA -koordinaatit ja 3 pääkomponentin selitysasteet."""
    centered = answer_matrix - answer_matrix.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    total_var = float(np.sum(s ** 2)) or 1.0
    var_exp = [round(float((s[i] ** 2) / total_var), 4) for i in range(min(3, len(s)))]
    raw_3d = u[:, :3] * s[:3]
    # Vakioidaan merkit niin että PC1 korreloi positiivisesti talous-oikeistoon / markkinoihin jos mahdollista
    scaled = _scale_svd_coords(raw_3d)
    return scaled, var_exp


def _tokenize_fi(text: str) -> List[str]:
    cleaned = re.sub(r"[^a-zäöå0-9\s]", " ", text.lower())
    words = [w for w in cleaned.split() if len(w) >= 4 and w not in FI_STOPWORDS]
    tokens: List[str] = []
    for w in words:
        # Käytetään sekä sanaa että 5-merkin alkupäätä (suomen taivutusmuotojen yhdistäminen)
        tokens.append(w)
        if len(w) >= 6:
            tokens.append(f"st:{w[:5]}")
    return tokens


def compute_text_embeddings_3d(
    texts: List[str],
    min_chars: int = 80,
    max_features: int = 1000,
) -> Tuple[List[Optional[List[float]]], List[float]]:
    """Laskee TF-IDF + SVD 3D -tekstiupotukset ehdokkaille, joilla on avoimia perusteluita."""
    valid_indices = [i for i, t in enumerate(texts) if len(t.strip()) >= min_chars]
    results: List[Optional[List[float]]] = [None] * len(texts)
    if len(valid_indices) < 6:
        return results, [0.0, 0.0, 0.0]

    doc_tokens: List[List[str]] = [_tokenize_fi(texts[i]) for i in valid_indices]
    df_counts: Counter[str] = Counter()
    for toks in doc_tokens:
        for tok in set(toks):
            df_counts[tok] += 1

    n_docs = len(valid_indices)
    max_df = int(0.85 * n_docs)
    vocab_items = [
        (tok, df)
        for tok, df in df_counts.items()
        if 3 <= df <= max_df
    ]
    # Valitaan informatiivisimmat termit (keski-yleiset, korkea erottelukyky)
    vocab_items.sort(key=lambda kv: kv[1], reverse=True)
    vocab = [tok for tok, _ in vocab_items[:max_features]]
    if len(vocab) < 6:
        return results, [0.0, 0.0, 0.0]

    tok_to_idx = {tok: j for j, tok in enumerate(vocab)}
    idf = np.array([math.log((1.0 + n_docs) / (1.0 + df_counts[tok])) + 1.0 for tok in vocab], dtype=float)

    tfidf = np.zeros((n_docs, len(vocab)), dtype=float)
    for row_idx, toks in enumerate(doc_tokens):
        if not toks:
            continue
        tf = Counter(toks)
        for tok, cnt in tf.items():
            col_idx = tok_to_idx.get(tok)
            if col_idx is not None:
                tfidf[row_idx, col_idx] = (1.0 + math.log(cnt)) * idf[col_idx]
        norm = float(np.linalg.norm(tfidf[row_idx]))
        if norm > 1e-12:
            tfidf[row_idx] /= norm

    centered = tfidf - tfidf.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    total_var = float(np.sum(s ** 2)) or 1.0
    var_exp = [round(float((s[i] ** 2) / total_var), 4) for i in range(min(3, len(s)))]
    coords = _scale_svd_coords(u[:, :3] * s[:3])

    for pos, orig_idx in enumerate(valid_indices):
        results[orig_idx] = [round(float(coords[pos, 0]), 4), round(float(coords[pos, 1]), 4), round(float(coords[pos, 2]), 4)]

    return results, var_exp


def compute_true_nd_neighbors(
    answer_matrix: np.ndarray,
    candidate_ids: List[int],
    parties: List[str],
    top_all: int = 5,
    top_cross: int = 3,
    top_far: int = 5,
) -> Tuple[Dict[int, List[List[Any]]], Dict[int, List[List[Any]]], Dict[int, List[List[Any]]]]:
    """Laskee aidot 30-ulotteiset lähimmät, puoluerajat ylittävät ja kauimmaiset naapurit täydessä kysymysavaruudessa."""
    norms = np.linalg.norm(answer_matrix, axis=1, keepdims=True)
    norms = np.where(norms < 1e-9, 1.0, norms)
    unit = answer_matrix / norms
    sim_mat = np.clip(unit @ unit.T, -1.0, 1.0)

    nn_all: Dict[int, List[List[Any]]] = {}
    nn_cross: Dict[int, List[List[Any]]] = {}
    nn_far: Dict[int, List[List[Any]]] = {}

    n = len(candidate_ids)
    for i in range(n):
        cid = candidate_ids[i]
        my_party = parties[i]
        order = np.argsort(-sim_mat[i])

        all_list: List[List[Any]] = []
        cross_list: List[List[Any]] = []
        for j in order:
            if j == i:
                continue
            cos_val = float(sim_mat[i, j])
            sim_pct = round(((cos_val + 1.0) / 2.0) * 100.0, 1)
            entry = [int(candidate_ids[j]), sim_pct, round(cos_val, 3)]
            if len(all_list) < top_all:
                all_list.append(entry)
            if parties[j] != my_party and len(cross_list) < top_cross:
                cross_list.append(entry)
            if len(all_list) >= top_all and len(cross_list) >= top_cross:
                break

        far_list: List[List[Any]] = []
        for j in order[::-1]:
            if j == i:
                continue
            cos_val = float(sim_mat[i, j])
            sim_pct = round(((cos_val + 1.0) / 2.0) * 100.0, 1)
            far_list.append([int(candidate_ids[j]), sim_pct, round(cos_val, 3)])
            if len(far_list) >= top_far:
                break

        nn_all[cid] = all_list
        nn_cross[cid] = cross_list
        nn_far[cid] = far_list

    return nn_all, nn_cross, nn_far


def export_3d_data() -> Path:
    """Laskee 4D-koordinaatit, 3D PCA/tekstiupotukset, 30D-lähinaapurit ja puoluekoheesion tiedostoon public/data_3d.json."""
    enriched_path = PROCESSED_DIR / "candidates_enriched.json"
    parquet_path = PROCESSED_DIR / "helsinki_analyzed.parquet"
    if not enriched_path.exists() or not parquet_path.exists():
        raise FileNotFoundError("Aineistot puuttuvat. Aja ensin 01..04.")

    with enriched_path.open("r", encoding="utf-8") as f:
        enriched: List[Dict[str, Any]] = json.load(f)

    if CUSTOM_PATH.exists():
        with CUSTOM_PATH.open("r", encoding="utf-8") as cf:
            custom_cands: List[Dict[str, Any]] = json.load(cf)
        existing_ids = {int(c["candidate_id"]) for c in enriched}
        for cc in custom_cands:
            if int(cc["candidate_id"]) not in existing_ids:
                enriched.append(cc)

    enriched_by_id = {int(c["candidate_id"]): c for c in enriched}
    df = pd.read_parquet(parquet_path)

    # Kaikki 30 kysymys-ID:tä vakiossa järjestyksessä
    all_qids_set = set()
    for c in enriched:
        ans_map, _ = _extract_answers_map(c)
        all_qids_set.update(ans_map.keys())
    all_qids = sorted(all_qids_set)
    qid_to_col = {qid: idx for idx, qid in enumerate(all_qids)}

    candidate_ids: List[int] = []
    parties: List[str] = []
    texts: List[str] = []
    dims_list: List[Dict[str, float]] = []
    raw_rows: List[np.ndarray] = []
    row_meta: List[Dict[str, Any]] = []

    for _, row in df.iterrows():
        cid = int(row["candidate_id"])
        cand_raw = enriched_by_id.get(cid, {})
        ans_map, combined_text = _extract_answers_map(cand_raw)

        vec = np.full(len(all_qids), np.nan, dtype=float)
        for qid, val in ans_map.items():
            col = qid_to_col.get(qid)
            if col is not None:
                vec[col] = (val - 3.0) / 2.0  # [-1, +1]

        dims = compute_4d_explicit_scores(ans_map)
        candidate_ids.append(cid)
        parties.append(str(row.get("party_short") or "MUUT"))
        texts.append(combined_text)
        dims_list.append(dims)
        raw_rows.append(vec)
        row_meta.append(
            {
                "id": cid,
                "num": int(row["election_number"]) if pd.notna(row["election_number"]) else None,
                "name": str(row.get("full_name") or ""),
                "party": str(row.get("party_short") or "MUUT"),
                "party_name": str(row.get("party_name") or "Muut"),
                "color": str(row.get("party_color") or "#6E6E6E"),
                "incumbent": bool(row.get("is_incumbent", False)),
                "has_text": bool(row.get("has_explanations", False)),
                "expl_count": int(row.get("explanation_count") or 0),
                "x_2d": round(float(row["x_total"]), 4),
                "y_2d": round(float(row["y_total"]), 4),
                "style": str(row.get("rhetorical_style") or ""),
                "summary": str(row.get("qualitative_summary") or ""),
            }
        )

    ans_matrix = np.vstack(raw_rows)
    # Imputoidaan mahdolliset yksittäiset puuttuvat vastaukset kysymyksen keskiarvolla
    col_means = np.nanmean(ans_matrix, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)
    inds = np.where(np.isnan(ans_matrix))
    ans_matrix[inds] = np.take(col_means, inds[1])

    pca_coords, pca_var = compute_pca_3d(ans_matrix)
    # Käännetään PC1 korreloimaan positiivisesti talousoikeiston (econ) kanssa luettavuuden vuoksi
    econ_arr = np.array([d["econ"] for d in dims_list], dtype=float)
    if np.corrcoef(pca_coords[:, 0], econ_arr)[0, 1] < 0:
        pca_coords[:, 0] *= -1.0

    text_coords, text_var = compute_text_embeddings_3d(texts)
    nn_all, nn_cross, nn_far = compute_true_nd_neighbors(ans_matrix, candidate_ids, parties, top_all=5, top_cross=3, top_far=5)

    candidates_out: List[Dict[str, Any]] = []
    for i, meta in enumerate(row_meta):
        cid = meta["id"]
        d = dims_list[i]
        candidates_out.append(
            {
                **meta,
                "dims": {
                    "econ": d["econ"],
                    "cultural": d["cultural"],
                    "globalism": d["globalism"],
                    "urban_rural": d["urban_rural"],
                    "ecology": d["ecology"],
                },
                "pca3d": [
                    round(float(pca_coords[i, 0]), 4),
                    round(float(pca_coords[i, 1]), 4),
                    round(float(pca_coords[i, 2]), 4),
                ],
                "text3d": text_coords[i],
                "nn_all": nn_all[cid],
                "nn_cross": nn_cross[cid],
                "nn_far": nn_far[cid],
            }
        )

    # Puoluekohtaiset 5D-keskipisteet ja sisäinen hajonta (koheesio)
    party_groups: Dict[str, List[Dict[str, Any]]] = {}
    for c in candidates_out:
        party_groups.setdefault(c["party"], []).append(c)

    party_stats: List[Dict[str, Any]] = []
    for party, members in party_groups.items():
        mat = np.array(
            [
                [
                    m["dims"]["econ"],
                    m["dims"]["cultural"],
                    m["dims"]["globalism"],
                    m["dims"]["urban_rural"],
                    m["dims"]["ecology"],
                ]
                for m in members
            ],
            dtype=float,
        )
        centroid = mat.mean(axis=0)
        dists = np.linalg.norm(mat - centroid, axis=1)
        spread_5d = float(np.sqrt(np.mean(dists ** 2))) if len(members) > 1 else 0.0
        party_stats.append(
            {
                "party": party,
                "party_name": members[0]["party_name"],
                "color": members[0]["color"],
                "n": len(members),
                "econ": round(float(centroid[0]), 3),
                "cultural": round(float(centroid[1]), 3),
                "globalism": round(float(centroid[2]), 3),
                "urban_rural": round(float(centroid[3]), 3),
                "ecology": round(float(centroid[4]), 3),
                "spread_4d": round(spread_5d, 3),
                "spread_5d": round(spread_5d, 3),
            }
        )

    ordered_parties = [p for p in MAJOR_PARTIES_ORDER if p in party_groups] + sorted(
        [p for p in party_groups if p not in MAJOR_PARTIES_ORDER]
    )
    party_stats.sort(key=lambda r: ordered_parties.index(r["party"]) if r["party"] in ordered_parties else 999)

    payload = {
        "meta": {
            "election": "Eduskuntavaalit 2023",
            "constituency": "Helsingin vaalipiiri",
            "total_candidates": len(candidates_out),
            "raw_question_count": len(all_qids),
            "ordered_parties": ordered_parties,
            "default_parties": [p for p in MAJOR_PARTIES_ORDER if p in party_groups],
            "pca_variance_explained": pca_var,
            "text_variance_explained": text_var,
            "text_embedded_candidates": sum(1 for t in text_coords if t is not None),
        },
        "dimensions": DIMENSION_META,
        "party_stats": party_stats,
        "candidates": candidates_out,
    }

    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    size_kb = OUT_JSON.stat().st_size / 1024.0
    logger.info(
        "Viety %d ehdokkaan 4D/3D-aineisto (%d raakakysymystä, PCA 3D selitys %.1f%%) -> %s (%.1f Kt)",
        len(candidates_out),
        len(all_qids),
        sum(pca_var) * 100.0,
        OUT_JSON,
        size_kb,
    )
    return OUT_JSON


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    export_3d_data()
