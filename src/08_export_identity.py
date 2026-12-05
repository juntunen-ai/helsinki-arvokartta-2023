"""Vaihe 8: Identiteettipolitiikka vs. premissiperustainen argumentaatio (Taso 1, 100 % toistettava).

Laskee kaikille 261 Helsingin 2023 eduskuntavaaliehdokkaalle 5 ideologianeutraalia
episteemistä ja argumentaatioulottuvuutta (0–100) suoraan 30 raakavastauksesta ja
avoimista suomenkielisistä perusteluteksteistä:

1. premise_depth       : Premissi- ja syy–seuraus-argumentaatio (0–100, korkea = syvä premissiperustelu)
2. template_conformity : Puolueen mallivastaus- / laumatekstisamankaltaisuus (0–100, korkea = kopioi puolueen tekstipohjaa)
3. party_lockin        : Äänestys- ja blokkikonformismi (0–100, korkea = seuraa tiukasti puolueen/blokin pakettia)
4. affective_framing   : Tunne- ja ryhmäidentiteettikehystys (0–100, korkea = vahva tunne-/me-vs-he-retoriikka)
5. absolutism          : Mustavalkoisuus vs. nyanssikyky (0–100, korkea = kategorinen/dogmaattinen)

Vie tiiviin tiedoston `public/data_identity.json` monidimensionaalista 2D-visualisointia varten.
"""

from __future__ import annotations

from collections import Counter, defaultdict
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
OUT_JSON = PUBLIC_DIR / "data_identity.json"

MAJOR_PARTIES_ORDER = ["KOK", "VIHR", "SDP", "VAS", "PS", "RKP", "KESK", "KD", "LIIK", "LIB"]

# 1. Premissi-, syy–seuraus- ja mekanismirakenteet (ideologianeutraali)
CAUSAL_PREMISE_CUES = (
    "koska", "jotta", "johtaa", "seuraa", "aiheuttaa", "edellyttää", "perustuu",
    "tutkimu", "näyttö", "tilasto", "vaikutu", "kustannu", "kannustin", "mekanism",
    "pitkällä aikavälillä", "lyhyellä aikavälillä", "vertailu", "ratkaisu", "keino",
    "veropohja", "päästökauppa", "palveluseteli", "perustulo", "kestävyys", "tuottavuus",
    "kohdenta", "priorisoi", "investoin", "rahoituspohja", "lainsäädän", "porrast",
)

# 2. Vaihtoehtoiskustannuksen ja vastanäkökulman tunnistaminen (nyanssi)
TRADEOFF_NUANCE_CUES = (
    "toisaalta", "vaikka", "kuitenkin", "samalla", "kipuraja", "riski", "haittapuol",
    "vastapaino", "reunaehto", "edellyttäen", "tasapaino", "riippuu", "tapauskohtais",
    "osittain", "huomioitava", "vastakkain", "kompromiss", "siirtymäaika", "harkit",
)

# 3. Symmetrinen ryhmäidentiteetti- ja me-vs-he-sanasto (koko poliittiselta kentältä!)
GROUP_IDENTITY_CUES = (
    "tavallinen kansa", "tavalliset ihmiset", "tavallisen suomalaisen", "me suomalaiset",
    "eliitti", "eliitin", "riistäj", "porvar", "vihervasemmist", "äärioikeist",
    "populist", "ideologinen", "ideologia", "etuoikeutet", "syrjity", "vähemmistöjen sorto",
    "suurituloiset", "rikkaat rikastuu", "köyhien kurist", "byrokraat", "holhou",
    "kansa vaatii", "kansan tahto", "meidän arvo", "suomalainen identiteetti",
    "vieras kulttuuri", "hyväveli", "päättäjien irtaant", "herrat", "luokkayhteiskun",
)

# 4. Vahva tunne- ja moraalileimaus (symmetrisesti kaikista suunnista)
AFFECTIVE_MORAL_CUES = (
    "häpeälli", "järjetön", "järjetöntä", "katastrof", "tuhois", "tuhoaa", "rikolli",
    "eläinrääkkäy", "epäinhimilli", "hulluut", "skandaal", "moraalit", "pelottav",
    "törke", "pöyristyttäv", "tuhlau", "kurjist", "vihapuhe", "sietämätön", "kammottav",
    "irvok", "julma", "julmuu", "hätäratkaisu", "paniik", "petos", "riisto", "tuomittav",
    "karmea", "surkea", "farssi", "käsittämätön",
)

# 5. Kategoriset ehdottomuusilmaisut (mustavalkoisuus)
CATEGORICAL_CUES = (
    "ehdottomasti", "ei missään nimessä", "täysin selvää", "ainoa oikea", "ei koskaan",
    "kategorisesti", "ilman muuta", "puhdasta", "täysin väärin", "selvästi väärin",
    "jyrkästi vastaan", "sataprosenttisesti", "ei ole mitään syytä", "ei todellakaan",
    "täytyy aina", "ei ikinä",
)

FI_STOPWORDS = {
    "että", "jotta", "koska", "kun", "jos", "vaikka", "mutta", "sekä", "tai", "myös",
    "kuin", "niin", "oli", "ole", "ovat", "ollut", "olisi", "voidaan", "voi", "pitää",
    "tulee", "tulla", "pitäisi", "on", "ei", "en", "et", "emme", "eivät", "ja", "se",
    "sen", "sitä", "siinä", "sillä", "tämä", "tätä", "tässä", "nämä", "ne", "niiden",
    "hän", "he", "me", "meidän", "minun", "mielestäni", "suomi", "suomen", "suomessa",
    "joka", "jotka", "jonka", "jossa", "joita", "joissa", "kuitenkin", "esimerkiksi",
    "vielä", "nyt", "aina", "hyvin", "paljon", "enemmän", "vähemmän", "kaikki", "kaikkien",
}

DIMENSION_META = {
    "premise_depth": {
        "key": "premise_depth",
        "label": "Premissi- & argumentaatiotaso",
        "short": "Premissit",
        "low": "Toteava / pinnallinen (0)",
        "high": "Syy–seuraus & trade-off (100)",
    },
    "template_conformity": {
        "key": "template_conformity",
        "label": "Mallivastaus- / laumatekstisamankaltaisuus",
        "short": "Mallivastaus",
        "low": "Omaperäinen sanamuoto (0)",
        "high": "Puolueen mallipohjan toisto (100)",
    },
    "party_lockin": {
        "key": "party_lockin",
        "label": "Äänestys- & blokkikonformismi",
        "short": "Blokkilukitus",
        "low": "Poikkileikkaava itsenäisyys (0)",
        "high": "Tiukka puolue-/blokkipaketti (100)",
    },
    "affective_framing": {
        "key": "affective_framing",
        "label": "Tunne- & ryhmäidentiteettikehystys",
        "short": "Tunnekehystys",
        "low": "Asiapohjainen kieli (0)",
        "high": "Tunne- ja me-vs-he-retoriikka (100)",
    },
    "absolutism": {
        "key": "absolutism",
        "label": "Mustavalkoisuus vs. nyanssikyky",
        "short": "Mustavalkoisuus",
        "low": "Puntaroiva / nyansoitu (0)",
        "high": "Kategorinen / mustavalkoinen (100)",
    },
}


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    if val is None or math.isnan(val) or math.isinf(val):
        return 0.0
    return float(max(lo, min(hi, round(float(val), 1))))


def _tokenize_simple(text: str) -> List[str]:
    cleaned = re.sub(r"[^a-zäöå0-9\s]", " ", text.lower())
    return [w for w in cleaned.split() if len(w) >= 3 and w not in FI_STOPWORDS]


def _extract_answers_and_expls(cand: Dict[str, Any]) -> Tuple[Dict[int, float], Dict[int, str]]:
    ans_map: Dict[int, float] = {}
    expl_map: Dict[int, str] = {}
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
                expl_map[qid] = re.sub(r"\s+", " ", expl.strip())
    return ans_map, expl_map


def _count_cue_hits(text_lower: str, cues: Tuple[str, ...]) -> int:
    return sum(text_lower.count(cue) for cue in cues)


def _compute_party_template_similarity(
    candidate_ids: List[int],
    parties: List[str],
    names: List[str],
    expl_maps: List[Dict[int, str]],
) -> Tuple[Dict[int, float], Dict[int, Optional[Dict[str, Any]]]]:
    """Laskee jokaiselle ehdokkaalle puolueen sisäisen kysymyskohtaisen TF-IDF-mallivastaussamankaltaisuuden."""
    # Ryhmitellään (party, qid) -> list of (cand_idx, text)
    buckets: Dict[Tuple[str, int], List[Tuple[int, str]]] = defaultdict(list)
    for idx, (party, emap) in enumerate(zip(parties, expl_maps)):
        for qid, txt in emap.items():
            if len(txt) >= 25:
                buckets[(party, qid)].append((idx, txt))

    per_cand_sims: Dict[int, List[float]] = defaultdict(list)
    best_match_per_cand: Dict[int, Tuple[float, int, int, str, str]] = {}

    for (party, qid), entries in buckets.items():
        if len(entries) < 2:
            continue
        doc_tokens = [_tokenize_simple(txt) for _, txt in entries]
        df = Counter()
        for toks in doc_tokens:
            for t in set(toks):
                df[t] += 1
        vocab = [t for t, c in df.items() if c >= 1]
        if not vocab:
            continue
        tok_idx = {t: j for j, t in enumerate(vocab)}
        n_docs = len(entries)
        idf = np.array([math.log((1.0 + n_docs) / (1.0 + df[t])) + 1.0 for t in vocab], dtype=float)

        mat = np.zeros((n_docs, len(vocab)), dtype=float)
        for r, toks in enumerate(doc_tokens):
            if not toks:
                continue
            tf = Counter(toks)
            for t, cnt in tf.items():
                mat[r, tok_idx[t]] = (1.0 + math.log(cnt)) * idf[tok_idx[t]]
            norm = float(np.linalg.norm(mat[r]))
            if norm > 1e-12:
                mat[r] /= norm

        sim_mat = np.clip(mat @ mat.T, 0.0, 1.0)
        for a in range(n_docs):
            cand_a_idx, txt_a = entries[a]
            best_s = -1.0
            best_b = -1
            for b in range(n_docs):
                if a == b:
                    continue
                if sim_mat[a, b] > best_s:
                    best_s = float(sim_mat[a, b])
                    best_b = b
            if best_b >= 0:
                per_cand_sims[cand_a_idx].append(best_s)
                prev = best_match_per_cand.get(cand_a_idx)
                if prev is None or best_s > prev[0]:
                    cand_b_idx, txt_b = entries[best_b]
                    best_match_per_cand[cand_a_idx] = (best_s, cand_b_idx, qid, txt_a, txt_b)

    scores: Dict[int, float] = {}
    matches: Dict[int, Optional[Dict[str, Any]]] = {}

    # Empiirinen skaalaus: tyypillinen omaperäinen saman puolueen teksti saa ~0.08–0.18,
    # selkeä mallivastauskopiointi saa >= 0.45–0.95.
    for idx, cid in enumerate(candidate_ids):
        sims = per_cand_sims.get(idx, [])
        if not sims:
            scores[cid] = 50.0  # Ei vertailupohjaa (esim. 0 perustelua tai 1 hengen puolue)
            matches[cid] = None
            continue
        mean_max = float(np.mean(sims))
        high_copy_ratio = sum(1 for s in sims if s >= 0.40) / len(sims)
        # Yhdistetään keskimääräinen samankaltaisuus ja selkeiden kopio-osumien osuus
        raw = min(1.0, (mean_max / 0.55) * 0.65 + high_copy_ratio * 0.35)
        scores[cid] = _clamp(raw * 100.0)

        bm = best_match_per_cand.get(idx)
        if bm is not None and bm[0] >= 0.25:
            best_s, other_idx, qid, my_txt, other_txt = bm
            matches[cid] = {
                "other_id": int(candidate_ids[other_idx]),
                "other_name": names[other_idx],
                "qid": int(qid),
                "sim_pct": round(best_s * 100.0, 1),
                "my_snippet": my_txt[:180] + ("…" if len(my_txt) > 180 else ""),
                "other_snippet": other_txt[:180] + ("…" if len(other_txt) > 180 else ""),
            }
        else:
            matches[cid] = None

    return scores, matches


def _compute_party_lockin(
    ans_matrix: np.ndarray,
    candidate_ids: List[int],
    parties: List[str],
) -> Dict[int, float]:
    """Laskee äänestys- ja blokkikonformismin (0–100):
    A) Leave-one-out kosinisamankaltaisuus oman puolueen 30D-keskiarvoon (60 %)
    B) Pääkomponenttilukkiutuminen (PC1-osuus ehdokkaan koko 30D-normista = ideologiapaketin seuranta, 40 %)
    """
    n = len(candidate_ids)
    # Keskitys + PC1 blokkipaketin mittarina
    centered = ans_matrix - ans_matrix.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    pc1 = vt[0]
    pc1_proj = centered @ pc1
    cand_norms = np.linalg.norm(centered, axis=1)
    pc1_share = np.where(cand_norms > 1e-9, np.abs(pc1_proj) / cand_norms, 0.5)

    by_party_indices: Dict[str, List[int]] = defaultdict(list)
    for i, p in enumerate(parties):
        by_party_indices[p].append(i)

    lockin_scores: Dict[int, float] = {}
    for i in range(n):
        cid = candidate_ids[i]
        p = parties[i]
        members = [j for j in by_party_indices[p] if j != i]
        if members:
            party_mean = ans_matrix[members].mean(axis=0)
            ni = float(np.linalg.norm(ans_matrix[i]))
            np_m = float(np.linalg.norm(party_mean))
            cos_p = float(np.dot(ans_matrix[i], party_mean) / (ni * np_m)) if ni > 1e-9 and np_m > 1e-9 else 0.0
            party_sim_01 = max(0.0, min(1.0, (cos_p + 0.2) / 1.2))
        else:
            party_sim_01 = 0.5

        # Skaalataan PC1-osuus tyypilliselle välille [0.20, 0.85] -> [0, 1]
        bundle_01 = max(0.0, min(1.0, (float(pc1_share[i]) - 0.20) / 0.65))
        lockin_scores[cid] = _clamp((0.60 * party_sim_01 + 0.40 * bundle_01) * 100.0)

    return lockin_scores


def _analyze_candidate_text_metrics(
    ans_map: Dict[int, float],
    expl_map: Dict[int, str],
) -> Tuple[float, float, float, Optional[List[Any]], Optional[List[Any]]]:
    """Palauttaa: (premise_depth, affective_framing, absolutism, best_premise_quote, strongest_affective_quote)."""
    expl_items = list(expl_map.items())
    expl_count = len(expl_items)
    all_text = " ".join(txt for _, txt in expl_items)
    words = re.findall(r"[a-zäöåA-ZÄÖÅ0-9%€]+", all_text)
    word_count = len(words)

    # Ääripäävastausten osuus (1 tai 5)
    ans_vals = list(ans_map.values())
    extreme_ratio = (sum(1 for v in ans_vals if v <= 1.0 or v >= 5.0) / len(ans_vals)) if ans_vals else 0.5

    if expl_count == 0 or word_count < 15:
        # Ei avoimia perusteluita -> matala premissisyvyys, neutraali tunnekehystys, korkeahko ääripäädogma
        premise = _clamp(6.0 + expl_count * 2.0)
        affective = 20.0
        absolutism = _clamp(40.0 + extreme_ratio * 45.0)
        return premise, affective, absolutism, None, None

    low = all_text.lower()
    per_100 = 100.0 / max(40.0, float(word_count))

    causal_hits = _count_cue_hits(low, CAUSAL_PREMISE_CUES)
    nuance_hits = _count_cue_hits(low, TRADEOFF_NUANCE_CUES)
    group_hits = _count_cue_hits(low, GROUP_IDENTITY_CUES)
    affect_hits = _count_cue_hits(low, AFFECTIVE_MORAL_CUES)
    cat_hits = _count_cue_hits(low, CATEGORICAL_CUES)
    quant_hits = len(re.findall(r"\b\d+(?:[.,]\d+)?\s*(?:%|€|euro|milj|mrd|vuot|prosent)", low))

    # 1. Premissi- ja syy–seuraus-argumentaatio (0–100)
    coverage = min(1.0, expl_count / 24.0)
    avg_words_per_expl = word_count / max(1, expl_count)
    depth_len = min(1.0, avg_words_per_expl / 38.0)
    causal_density = min(1.0, (causal_hits * per_100) / 4.2)
    nuance_density = min(1.0, (nuance_hits * per_100) / 2.4)
    quant_bonus = min(1.0, quant_hits / 6.0)
    premise_score = _clamp(
        (0.24 * coverage + 0.22 * depth_len + 0.28 * causal_density + 0.18 * nuance_density + 0.08 * quant_bonus) * 100.0
    )

    # 2. Tunne- ja ryhmäidentiteettikehystys (0–100)
    exclam_hits = all_text.count("!")
    affect_rate = (group_hits * 1.6 + affect_hits * 1.4 + exclam_hits * 0.45) * per_100
    affective_score = _clamp(min(1.0, affect_rate / 2.6) * 100.0)

    # 3. Mustavalkoisuus vs. nyanssikyky (0–100)
    cat_rate = cat_hits * per_100
    nuance_rate = nuance_hits * per_100
    text_rigidity = min(1.0, max(0.0, 0.45 + (cat_rate - nuance_rate * 0.55) / 2.4))
    # Jos ehdokkaalla on vahva premissisyvyys, ääripäävastaukset (1/5) saavat kevyemmän "dogmapainon"
    unjustified_extreme = extreme_ratio * (1.0 - 0.45 * (premise_score / 100.0))
    absolutism_score = _clamp((0.52 * unjustified_extreme + 0.48 * text_rigidity) * 100.0)

    # Etsitään konkreettiset tekstitodisteet (paras premissiperustelu + vahvin tunne-/ryhmälause)
    best_premise: Optional[Tuple[float, int, str]] = None
    best_affect: Optional[Tuple[float, int, str]] = None

    for qid, txt in expl_items:
        tlow = txt.lower()
        p_val = (
            _count_cue_hits(tlow, CAUSAL_PREMISE_CUES) * 1.5
            + _count_cue_hits(tlow, TRADEOFF_NUANCE_CUES) * 1.8
            + len(re.findall(r"\b\d+(?:[.,]\d+)?\s*(?:%|€|milj|mrd)", tlow)) * 2.0
            + min(3.0, len(txt) / 140.0)
        )
        if best_premise is None or p_val > best_premise[0]:
            best_premise = (p_val, qid, txt)

        a_val = (
            _count_cue_hits(tlow, GROUP_IDENTITY_CUES) * 2.2
            + _count_cue_hits(tlow, AFFECTIVE_MORAL_CUES) * 2.0
            + _count_cue_hits(tlow, CATEGORICAL_CUES) * 1.1
            + txt.count("!") * 0.6
        )
        if a_val > 0 and (best_affect is None or a_val > best_affect[0]):
            best_affect = (a_val, qid, txt)

    premise_quote = (
        [int(best_premise[1]), best_premise[2][:240] + ("…" if len(best_premise[2]) > 240 else "")]
        if best_premise
        else None
    )
    affect_quote = (
        [int(best_affect[1]), best_affect[2][:240] + ("…" if len(best_affect[2]) > 240 else "")]
        if best_affect
        else None
    )
    return premise_score, affective_score, absolutism_score, premise_quote, affect_quote


def export_identity_data() -> Path:
    """Laskee 5-ulotteisen Identiteetti vs. Argumentaatio -analyysin tiedostoon public/data_identity.json."""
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

    all_qids_set = set()
    for c in enriched:
        amap, _ = _extract_answers_and_expls(c)
        all_qids_set.update(amap.keys())
    all_qids = sorted(all_qids_set)
    qid_to_col = {q: idx for idx, q in enumerate(all_qids)}

    candidate_ids: List[int] = []
    parties: List[str] = []
    names: List[str] = []
    ans_maps: List[Dict[int, float]] = []
    expl_maps: List[Dict[int, str]] = []
    raw_rows: List[np.ndarray] = []
    row_meta: List[Dict[str, Any]] = []

    for _, row in df.iterrows():
        cid = int(row["candidate_id"])
        cand_raw = enriched_by_id.get(cid, {})
        amap, emap = _extract_answers_and_expls(cand_raw)

        vec = np.full(len(all_qids), np.nan, dtype=float)
        for qid, val in amap.items():
            col = qid_to_col.get(qid)
            if col is not None:
                vec[col] = (val - 3.0) / 2.0

        candidate_ids.append(cid)
        parties.append(str(row.get("party_short") or "MUUT"))
        names.append(str(row.get("full_name") or ""))
        ans_maps.append(amap)
        expl_maps.append(emap)
        raw_rows.append(vec)
        row_meta.append(
            {
                "id": cid,
                "name": str(row.get("full_name") or ""),
                "party": str(row.get("party_short") or "MUUT"),
                "party_name": str(row.get("party_name") or "Muut"),
                "color": str(row.get("party_color") or "#6E6E6E"),
                "expl_count": len(emap),
                "word_count": sum(len(t.split()) for t in emap.values()),
                "has_text": len(emap) > 0,
            }
        )

    ans_matrix = np.vstack(raw_rows)
    col_means = np.nanmean(ans_matrix, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)
    inds = np.where(np.isnan(ans_matrix))
    ans_matrix[inds] = np.take(col_means, inds[1])

    template_scores, template_matches = _compute_party_template_similarity(candidate_ids, parties, names, expl_maps)
    lockin_scores = _compute_party_lockin(ans_matrix, candidate_ids, parties)

    prelim: List[Dict[str, Any]] = []
    for i, meta in enumerate(row_meta):
        cid = meta["id"]
        premise, affective, absolutism, premise_q, affect_q = _analyze_candidate_text_metrics(ans_maps[i], expl_maps[i])
        tmpl = template_scores[cid]
        lockin = lockin_scores[cid]

        rational_axis = _clamp(0.65 * premise + 0.20 * (100.0 - absolutism) + 0.15 * (100.0 - tmpl))
        identity_axis = _clamp(0.40 * lockin + 0.35 * tmpl + 0.25 * affective)

        prelim.append(
            {
                **meta,
                "dims": {
                    "premise_depth": premise,
                    "template_conformity": tmpl,
                    "party_lockin": lockin,
                    "affective_framing": affective,
                    "absolutism": absolutism,
                },
                "rational_axis": rational_axis,
                "identity_axis": identity_axis,
                "evidence": {
                    "premise_quote": premise_q,
                    "affective_quote": affect_q,
                    "template_match": template_matches[cid],
                },
            }
        )

    # Mediaanirajat datavetoisille 4 arkkityypille
    med_x = round(float(np.median([c["rational_axis"] for c in prelim])), 1)
    med_y = round(float(np.median([c["identity_axis"] for c in prelim])), 1)

    for c in prelim:
        high_r = c["rational_axis"] >= med_x
        high_i = c["identity_axis"] >= med_y
        if high_r and not high_i:
            c["archetype"] = "Itsenäinen premissiajattelija"
        elif high_r and high_i:
            c["archetype"] = "Puolueuskollinen asiantuntija"
        elif not high_r and high_i:
            c["archetype"] = "Mallivastaus- / laumavastaaja"
        else:
            c["archetype"] = "Tunne- / protestivastaaja"

    # Puoluekohtaiset keskiarvot 5 ulottuvuudelle
    party_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in prelim:
        party_groups[c["party"]].append(c)

    party_stats: List[Dict[str, Any]] = []
    for party, members in party_groups.items():
        n = len(members)
        avg = lambda k: round(sum(m["dims"][k] for m in members) / n, 1)
        party_stats.append(
            {
                "party": party,
                "party_name": members[0]["party_name"],
                "color": members[0]["color"],
                "n": n,
                "premise_depth": avg("premise_depth"),
                "template_conformity": avg("template_conformity"),
                "party_lockin": avg("party_lockin"),
                "affective_framing": avg("affective_framing"),
                "absolutism": avg("absolutism"),
                "rational_axis": round(sum(m["rational_axis"] for m in members) / n, 1),
                "identity_axis": round(sum(m["identity_axis"] for m in members) / n, 1),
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
            "total_candidates": len(prelim),
            "median_rational": med_x,
            "median_identity": med_y,
            "ordered_parties": ordered_parties,
            "default_parties": [p for p in MAJOR_PARTIES_ORDER if p in party_groups],
        },
        "dimensions": DIMENSION_META,
        "party_stats": party_stats,
        "candidates": prelim,
    }

    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    size_kb = OUT_JSON.stat().st_size / 1024.0
    logger.info("Viety %d ehdokkaan Identiteetti vs. Argumentaatio -aineisto -> %s (%.1f Kt)", len(prelim), OUT_JSON, size_kb)
    return OUT_JSON


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    export_identity_data()
