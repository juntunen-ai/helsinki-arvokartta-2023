"""Laskee ja vie Ylen eduskuntavaalien 2015, 2019 ja 2023 puoluetason aikasarjan tiedostoon public/history.json.

Metodologia:
- Kukin vaalivuosi (2015, 2019, 2023) standardoidaan Z-pisteiksi suhteessa 8 pysyvän
  eduskuntapuolueen (VAS, VIHR, SDP, RKP, KESK, KOK, KD, PS) tasapainotettuun keskiarvoon
  ja hajontaan. Näin kysymyspatteriston vaihtuminen tai pienpuolueiden määrän vaihtelu
  eivät vääristä puolueiden suhteellista liikettä toisiinsa nähden.
- Lisäksi lasketaan suorat ankkurikysymysvertailut (2019 -> 2023, Likert 1–5) kuudessa
  yhteisessä tai lähes identtisessä teemaväittämässä.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HISTORY_DIR = PROJECT_ROOT / "data" / "history"
PUBLIC_DIR = PROJECT_ROOT / "public"
OUT_JSON = PUBLIC_DIR / "history.json"

URLS = {
    "2015": "https://raw.githubusercontent.com/Koivisto/vaalikonedatavisu/master/data_yle.csv",
    "2019": "https://raw.githubusercontent.com/jennilintum/vaalikone2019.github.io/master/eduskuntavaalit2019_data.csv",
    "2023": "https://old-vaalikone.yle.fi/vaalikone/eduskuntavaalit2023/Eduskuntavaalit%202023%20vastausdata%20-%20Kaikki%20vaalipiirit%20-%20anonyymi.csv",
}

CORE_8_PARTIES = ["VAS", "VIHR", "SDP", "RKP", "KESK", "KOK", "KD", "PS"]
ALL_TRACKED_PARTIES = ["KOK", "VIHR", "SDP", "VAS", "PS", "RKP", "KESK", "KD", "LIIK", "LIB"]

PARTY_META: Dict[str, Dict[str, str]] = {
    "KOK": {"name": "Kokoomus", "color": "#006288"},
    "VIHR": {"name": "Vihreät", "color": "#61BF1A"},
    "SDP": {"name": "SDP", "color": "#E11931"},
    "VAS": {"name": "Vasemmistoliitto", "color": "#BF1E24"},
    "PS": {"name": "Perussuomalaiset", "color": "#FFD500"},
    "RKP": {"name": "RKP", "color": "#FFDD93"},
    "KESK": {"name": "Keskusta", "color": "#349A2B"},
    "KD": {"name": "Kristillisdemokraatit", "color": "#18359B"},
    "LIIK": {"name": "Liike Nyt", "color": "#AE2573"},
    "LIB": {"name": "Liberaalipuolue", "color": "#F95900"},
}

# 2019 Eduskuntavaalit (sarakkeiden indeksit yle_ev2019.csv-tiedostossa)
MAP_2019: Dict[int, Tuple[str, int, float]] = {
    # X: -1 Vasemmisto ... +1 Oikeisto
    7: ("X", +1, 1.6),   # menoja karsimalla kuin veroja kiristämällä
    8: ("X", -1, 1.0),   # perustulo
    10: ("X", -1, 1.5),  # sote ensisijaisesti julkisina
    11: ("X", +1, 1.5),  # vanhustenhoidon ulkoistaminen yksityisille
    18: ("X", -1, 1.1),  # oppivelvollisuuden laajentaminen
    27: ("X", +1, 1.1),  # oikein että jotkut ryhmät paremmassa asemassa
    # Y: -1 Liberaali/GAL ... +1 Konservatiivi/TAN
    3: ("Y", -1, 1.5),   # edelläkävijä ilmastonmuutoksessa
    4: ("Y", +1, 1.4),   # ei pidä kiirehtiä kieltämään bensa/dieselautoja
    5: ("Y", -1, 1.3),   # ohjata syömään vähemmän lihaa
    6: ("Y", -1, 1.4),   # metsiä hakataan liikaa
    9: ("Y", +1, 1.1),   # euron ulkopuolella paremmin
    12: ("Y", -1, 1.1),  # eutanasia
    13: ("Y", -1, 1.5),  # sukupuolen korjaaminen alle 18v
    17: ("Y", -1, 1.2),  # perhevapaat tasan
    21: ("Y", +1, 1.6),  # maahanmuuttajien kasvu lisännyt turvattomuutta
    22: ("Y", -1, 1.3),  # työperäisen maahanmuuton lisääminen
    24: ("Y", -1, 1.1),  # vihapuhe rangaistavaksi
    25: ("Y", +1, 1.6),  # perinteiset arvot hyvän elämän perusta
    26: ("Y", +1, 1.5),  # kovia keinoja järjestyksen puolustamiseksi
    30: ("Y", +1, 1.2),  # pyhiä tai yksilöä suurempia asioita
}

# 2023 Eduskuntavaalit (sarakkeiden indeksit yle_ev2023_all.csv-tiedostossa)
MAP_2023: Dict[int, Tuple[str, int, float]] = {
    # X: -1 Vasemmisto ... +1 Oikeisto
    3: ("X", +1, 1.0),   # syrjäseuduilla vähemmän julkisia palveluja
    4: ("X", +1, 1.4),   # liian helppo elää tukien varassa
    23: ("X", +1, 1.6),  # menoja vähentämällä kuin veroja korottamalla
    24: ("X", -1, 1.5),  # lisää velkaa kuin vähennettävä palveluita
    25: ("X", -1, 1.5),  # pääomatulojen verotusta kiristettävä
    26: ("X", +1, 1.4),  # palkoista sovittava työpaikoilla
    27: ("X", +1, 1.4),  # ansiosidonnaisen kestoa lyhennettävä
    28: ("X", -1, 1.1),  # takuueläkettä korotettava
    29: ("X", -1, 1.0),  # maksuton terapia alle 30v
    31: ("X", -1, 1.5),  # sote ensisijaisesti julkisina
    35: ("X", +1, 1.1),  # hoitajamitoitusta kevennettävä
    36: ("X", +1, 1.3),  # lukukausimaksut suomalaisille
    37: ("X", -1, 1.0),  # koulutuksen rahoitusta lisättävä
    43: ("X", +1, 1.1),  # saatavuusharkinta pois
    # Y: -1 Liberaali/GAL ... +1 Konservatiivi/TAN
    2: ("Y", -1, 1.5),   # kolmas virallinen sukupuoli
    6: ("Y", +1, 1.3),   # turkistarhaus sallittava
    8: ("Y", -1, 1.3),   # lihantuotannon tukea vähennettävä
    10: ("Y", -1, 1.4),  # metsähakkuita rajoitettava
    11: ("Y", -1, 1.2),  # ohjata kuluttamaan vähemmän
    12: ("Y", -1, 1.3),  # suojella luonnontilaiset metsät
    13: ("Y", -1, 1.5),  # edelläkävijä ilmastonmuutoksessa
    17: ("Y", +1, 1.2),  # päätösvaltaa EU:lta jäsenvaltioille
    21: ("Y", +1, 1.4),  # kehitysyhteistyöstä leikattava
    32: ("Y", -1, 1.3),  # kannabis laillistettava
    33: ("Y", +1, 1.3),  # ei käyttöhuoneita
    41: ("Y", +1, 1.6),  # vähemmän kiintiöpakolaisia
    42: ("Y", -1, 1.3),  # työperäinen maahanmuutto
    44: ("Y", +1, 1.4),  # rikoksia tehneiden karkottaminen helpommaksi
    46: ("Y", +1, 1.4),  # bensan ja dieselin veroa alennettava
    47: ("Y", +1, 1.0),  # ruotsi vapaaehtoiseksi
}

# Suoraan vertailtavat ankkuriväittämät 2019 <-> 2023 (asteikko 1–5)
ANCHOR_QUESTIONS = [
    {
        "id": "climate_leader",
        "label": "Ilmastonmuutoksen edelläkävijyys",
        "axis": "Arvot (Y)",
        "direction_hint": "5 = samaa mieltä (vihreä / liberaali)",
        "q2019": "Suomen pitää olla edelläkävijä ilmastonmuutoksen vastaisessa taistelussa, vaikka se aiheuttaisi suomalaisille kustannuksia.",
        "q2023": "Suomen pitää olla edelläkävijä ilmastonmuutoksen hidastamisessa, vaikka se aiheuttaisi suomalaisille kustannuksia.",
        "c19": 3,
        "c23": 13,
    },
    {
        "id": "forests",
        "label": "Metsähakkuiden rajoittaminen",
        "axis": "Arvot (Y)",
        "direction_hint": "5 = samaa mieltä (vihreä / liberaali)",
        "q2019": "Metsiä hakataan Suomessa liikaa.",
        "q2023": "Metsähakkuita pitää rajoittaa ilmastopäästöjä poistavien hiilinielujen kasvattamiseksi.",
        "c19": 6,
        "c23": 10,
    },
    {
        "id": "meat_climate",
        "label": "Lihantuotannon / kulutuksen ilmastotoimet",
        "axis": "Arvot (Y)",
        "direction_hint": "5 = samaa mieltä (vihreä / liberaali)",
        "q2019": "Valtion pitää ohjata suomalaiset syömään vähemmän lihaa esimerkiksi verotuksen avulla.",
        "q2023": "Lihantuotannon tukea tulee vähentää ilmastosyistä.",
        "c19": 5,
        "c23": 8,
    },
    {
        "id": "work_immigration",
        "label": "Työperäinen maahanmuutto",
        "axis": "Arvot (Y)",
        "direction_hint": "5 = samaa mieltä (liberaali / avoin)",
        "q2019": "Sosiaali- ja terveyspalveluiden rahoittaminen vaatii työperäisen maahanmuuton merkittävää lisäämistä.",
        "q2023": "Työperäistä maahanmuuttoa tarvitaan suomalaisen hyvinvointiyhteiskunnan ylläpitämiseksi.",
        "c19": 22,
        "c23": 42,
    },
    {
        "id": "spending_vs_taxes",
        "label": "Menoleikkaukset ennen veronkorotuksia",
        "axis": "Talous (X)",
        "direction_hint": "5 = samaa mieltä (talousoikeisto)",
        "q2019": "Kun valtion menoja ja tuloja tasapainotetaan, se on tehtävä mieluummin menoja karsimalla kuin veroja kiristämällä.",
        "q2023": "Kun valtion menoja ja tuloja tasapainotetaan, se on tehtävä mieluummin menoja vähentämällä kuin veroja korottamalla.",
        "c19": 7,
        "c23": 23,
    },
    {
        "id": "public_sote",
        "label": "Sote ensisijaisesti julkisina palveluina",
        "axis": "Talous (X)",
        "direction_hint": "5 = samaa mieltä (talousvasemmisto)",
        "q2019": "Sosiaali- ja terveyspalvelut on tuotettava ensisijaisesti julkisina palveluina.",
        "q2023": "Sosiaali- ja terveyspalvelut on tuotettava ensisijaisesti julkisina palveluina.",
        "c19": 10,
        "c23": 31,
    },
]


def _ensure_file(path: Path, url: str) -> Path:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size == 0:
        logger.info("Ladataan %s -> %s", url, path.name)
        resp = requests.get(url, timeout=30, headers={"User-Agent": "HelsinkiVaalikoneAnalyysi/1.0"})
        resp.raise_for_status()
        path.write_bytes(resp.content)
    return path


def normalize_party(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    for keys, code in [
        (("kokoomus",), "KOK"),
        (("vihre",), "VIHR"),
        (("sosialidemokraat", "sdp"), "SDP"),
        (("vasemmistoliitto",), "VAS"),
        (("perussuomalai",), "PS"),
        (("ruotsalainen", "rkp"), "RKP"),
        (("keskusta",), "KESK"),
        (("kristillisdemokraat",), "KD"),
        (("liike nyt",), "LIIK"),
        (("liberaalipuolue",), "LIB"),
    ]:
        if any(k in s for k in keys):
            return code
    return "MUUT"


def _scale_likert(series: pd.Series, polarity: int) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce")
    vals = vals.where(vals.between(1, 5))
    return polarity * ((vals - 3.0) / 2.0)


def _compute_weighted_axes(df: pd.DataFrame, mapping: Dict[int, Tuple[str, int, float]]) -> Tuple[pd.Series, pd.Series]:
    def _axis(axis_name: str) -> pd.Series:
        num = pd.Series(0.0, index=df.index)
        den = pd.Series(0.0, index=df.index)
        for col_idx, (ax, pol, w) in mapping.items():
            if ax != axis_name:
                continue
            sc = _scale_likert(df.iloc[:, col_idx], pol)
            mask = sc.notna()
            num = num + sc.fillna(0.0) * w
            den = den + mask.astype(float) * w
        return (num / den.replace(0, np.nan)).clip(-1.0, 1.0)

    return _axis("X"), _axis("Y")


def _standardize_anchored(df: pd.DataFrame) -> pd.DataFrame:
    """Standardoi X ja Y suhteessa 8 pysyvän eduskuntapuolueen tasapainotettuun keskiarvoon."""
    core = df[df["party"].isin(CORE_8_PARTIES)]
    party_means = core.groupby("party")[["x_raw", "y_raw"]].mean()
    mx, my = float(party_means["x_raw"].mean()), float(party_means["y_raw"].mean())
    sx, sy = float(core["x_raw"].std()), float(core["y_raw"].std())

    out = df.copy()
    out["x_z"] = (out["x_raw"] - mx) / sx
    out["y_z"] = (out["y_raw"] - my) / sy
    # Kartalle sovitettu [-1, +1] skaalaus (1.65 sigma = 1.0) säilyttäen Z-arvojen suhteellisuuden
    out["x_scaled"] = (out["x_z"] / 1.65).clip(-1.0, 1.0)
    out["y_scaled"] = (out["y_z"] / 1.65).clip(-1.0, 1.0)
    return out


def _summarize_scope(dfs: Dict[int, pd.DataFrame], helsinki_only: bool) -> Dict[str, Any]:
    parties_out: Dict[str, Any] = {}
    totals_by_year: Dict[str, int] = {}

    for yr, df in dfs.items():
        sub_all = df[df["is_hki"]] if helsinki_only else df
        totals_by_year[str(yr)] = int(len(sub_all))

    for p in ALL_TRACKED_PARTIES:
        series = []
        for yr in (2015, 2019, 2023):
            df = dfs[yr]
            sub = df[(df["party"] == p) & (df["is_hki"] if helsinki_only else True)]
            sub = sub.dropna(subset=["x_z", "y_z"])
            if len(sub) < 4:
                continue
            y_vals = [round(float(v), 2) for v in sorted(sub["y_z"].tolist())]
            x_vals = [round(float(v), 2) for v in sorted(sub["x_z"].tolist())]
            series.append(
                {
                    "year": yr,
                    "n": int(len(sub)),
                    "x_z": round(float(sub["x_z"].mean()), 3),
                    "y_z": round(float(sub["y_z"].mean()), 3),
                    "x_scaled": round(float(sub["x_scaled"].mean()), 3),
                    "y_scaled": round(float(sub["y_scaled"].mean()), 3),
                    "x_std": round(float(sub["x_z"].std()), 3),
                    "y_std": round(float(sub["y_z"].std()), 3),
                    "cons_pct": round(float((sub["y_z"] > 0).mean() * 100.0), 1),
                    "y_dist": y_vals,
                    "x_dist": x_vals,
                }
            )
        if series:
            parties_out[p] = {
                "party": p,
                "name": PARTY_META[p]["name"],
                "color": PARTY_META[p]["color"],
                "points": series,
            }

    return {
        "totals_by_year": totals_by_year,
        "total_candidates": sum(totals_by_year.values()),
        "parties": parties_out,
    }


def _compute_anchors(df19: pd.DataFrame, df23: pd.DataFrame, helsinki_only: bool) -> List[Dict[str, Any]]:
    d19 = df19[df19["is_hki"]] if helsinki_only else df19
    d23 = df23[df23["is_hki"]] if helsinki_only else df23

    out: List[Dict[str, Any]] = []
    for aq in ANCHOR_QUESTIONS:
        s19_all = pd.to_numeric(d19.iloc[:, aq["c19"]], errors="coerce")
        s19_all = s19_all.where(s19_all.between(1, 5))
        s23_all = pd.to_numeric(d23.iloc[:, aq["c23"]], errors="coerce")
        s23_all = s23_all.where(s23_all.between(1, 5))

        by_party: Dict[str, Dict[str, float]] = {}
        for p in ALL_TRACKED_PARTIES:
            p19 = s19_all[d19["party"] == p].dropna()
            p23 = s23_all[d23["party"] == p].dropna()
            if len(p19) >= 4 and len(p23) >= 4:
                m19, m23 = float(p19.mean()), float(p23.mean())
                by_party[p] = {
                    "y2019": round(m19, 2),
                    "y2023": round(m23, 2),
                    "delta": round(m23 - m19, 2),
                }

        all19, all23 = float(s19_all.mean()), float(s23_all.mean())
        out.append(
            {
                "id": aq["id"],
                "label": aq["label"],
                "axis": aq["axis"],
                "direction_hint": aq["direction_hint"],
                "q2019": aq["q2019"],
                "q2023": aq["q2023"],
                "all": {
                    "y2019": round(all19, 2),
                    "y2023": round(all23, 2),
                    "delta": round(all23 - all19, 2),
                },
                "by_party": by_party,
            }
        )
    return out


def export_history() -> Path:
    p15 = _ensure_file(HISTORY_DIR / "yle_ev2015_koivisto.csv", URLS["2015"])
    p19 = _ensure_file(HISTORY_DIR / "yle_ev2019.csv", URLS["2019"])
    p23 = _ensure_file(HISTORY_DIR / "yle_ev2023_all.csv", URLS["2023"])

    # 2015
    df15 = pd.read_csv(p15)
    df15["party"] = df15["party"].map(normalize_party)
    df15["is_hki"] = df15["district"].str.contains("Helsingi", na=False)
    df15["x_raw"] = pd.to_numeric(df15["oik"], errors="coerce")
    df15["y_raw"] = (pd.to_numeric(df15["nat"], errors="coerce") - pd.to_numeric(df15["lib"], errors="coerce")) / 2.0
    df15 = _standardize_anchored(df15)

    # 2019
    df19 = pd.read_csv(p19, sep=";", encoding="utf-8-sig", low_memory=False)
    df19["party"] = df19["puolue"].map(normalize_party)
    df19["is_hki"] = df19["vaalipiiri"].str.contains("Helsingi", na=False)
    df19["x_raw"], df19["y_raw"] = _compute_weighted_axes(df19, MAP_2019)
    df19 = _standardize_anchored(df19)

    # 2023
    df23 = pd.read_csv(p23, encoding="utf-8-sig", low_memory=False)
    df23["party"] = df23["puolue"].map(normalize_party)
    df23["is_hki"] = df23["vaalipiiri"].str.contains("Helsingi", na=False)
    df23["x_raw"], df23["y_raw"] = _compute_weighted_axes(df23, MAP_2023)
    df23 = _standardize_anchored(df23)

    dfs = {2015: df15, 2019: df19, 2023: df23}

    payload = {
        "meta": {
            "years": [2015, 2019, 2023],
            "anchor_parties": CORE_8_PARTIES,
            "tracked_parties": ALL_TRACKED_PARTIES,
            "sources": {
                "2015": "Yle Vaalikone – Eduskuntavaalit 2015 (CC BY 4.0, Koivisto/Yle-akselit)",
                "2019": "Yle Vaalikone – Eduskuntavaalit 2019 (avoin data CSV)",
                "2023": "Yle Vaalikone – Eduskuntavaalit 2023 (avoin data CSV, kaikki vaalipiirit)",
            },
            "methodology": (
                "Kunkin vaalivuoden talous- (X) ja arvoakseli (Y) standardoidaan Z-pisteiksi "
                "suhteessa 8 pysyvän eduskuntapuolueen (VAS, VIHR, SDP, RKP, KESK, KOK, KD, PS) "
                "tasapainotettuun keskiarvoon ja hajontaan. Näin vaalikoneen kysymyspatteriston "
                "vaihtuminen ei vääristä puolueiden suhteellista liikettä."
            ),
        },
        "scopes": {
            "finland": {
                "label": "Koko Suomi",
                **_summarize_scope(dfs, helsinki_only=False),
                "anchors": _compute_anchors(df19, df23, helsinki_only=False),
            },
            "helsinki": {
                "label": "Helsingin vaalipiiri",
                **_summarize_scope(dfs, helsinki_only=True),
                "anchors": _compute_anchors(df19, df23, helsinki_only=True),
            },
        },
    }

    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    size_kb = OUT_JSON.stat().st_size / 1024.0
    logger.info("Tallennettu historiadata %s (%.1f Kt)", OUT_JSON, size_kb)
    return OUT_JSON


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    export_history()
