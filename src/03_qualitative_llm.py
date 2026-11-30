"""Vaihe 3b: Ehdokkaiden avoimien perusteluiden laadullinen analyysi (Gemini API / Structured Outputs)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types
import numpy as np
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LLM_CACHE_DIR = PROJECT_ROOT / "data" / "llm_cache"

# Ladataan 04_coordinates apufunktiot numeerista vertailukohtaa varten
_coord_spec = importlib.util.spec_from_file_location("coordinates_mod", PROJECT_ROOT / "src" / "04_coordinates.py")
_coords = importlib.util.module_from_spec(_coord_spec)
assert _coord_spec is not None and _coord_spec.loader is not None
sys.modules[_coord_spec.name] = _coords
_coord_spec.loader.exec_module(_coords)


class CandidateQualitativeProfile(BaseModel):
    """Pydantic-skeema ehdokkaan laadulliselle profiilille (SPEC.md)."""

    candidate_id: int
    x_qualitative_score: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description="Talousoikeisto (+1.0) vs. Talousvasemmisto (-1.0) sanallisten perusteluiden ja taustan perusteella.",
    )
    y_qualitative_score: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description="Arvokonservatiivi/TAN (+1.0) vs. Arvoliberaali/Vihreä/GAL (-1.0) sanallisten perusteluiden perusteella.",
    )
    helsinki_focus_themes: List[str] = Field(
        ...,
        description="3-5 keskeistä teemaa (esim. asuntopolitiikka, kaavoitus, lähiluonto, sote, verotus).",
    )
    rhetorical_style: str = Field(
        ...,
        description="Retorinen tyyli: esim. 'Pragmaattinen asiantuntija', 'Ideologinen haastaja', 'Konsensushakuinen'.",
    )
    contradictions_or_nuances: str = Field(
        ...,
        description="Mahdolliset ristiriidat numerovastauksen ja sanallisen perustelun välillä tai poikkeamat oman puolueen linjasta.",
    )
    qualitative_summary: str = Field(
        ...,
        description="Tiivis 2-3 lauseen analyysi ehdokkaan poliittisesta profiilista perusteluiden valossa.",
    )


def build_candidate_prompt(cand: Dict[str, Any], x_num: float, y_num: float) -> str:
    """Koostaa ehdokkaan taustatiedot ja avoimet vaalikoneperustelut kielimallin syötteeksi."""
    promises = "; ".join(cand.get("election_promises", [])) or "Ei ilmoitettu"
    explanations = cand.get("explanations_by_theme", [])
    expl_lines = []
    for item in explanations:
        expl_lines.append(
            f"- [{item.get('category')}] Väite (Q{item.get('question_id')}): \"{item.get('question_text')}\" | "
            f"Numerovastaus (1-5): {item.get('answer')} | Sanallinen perustelu: \"{item.get('explanation')}\""
        )
    expl_block = "\n".join(expl_lines) if expl_lines else "Ei sanallisia perusteluita."

    return f"""Analysoi seuraavan Helsingin vaalipiirin ehdokkaan poliittinen profiili Ylen vaalikoneen avoimien perusteluiden ja taustatietojen pohjalta.

EHDOKKAAN TAUSTATIEDOT:
- ID: {cand['candidate_id']}
- Nimi: {cand.get('full_name')} (äänestysnumero: {cand.get('election_number')})
- Puolue: {cand.get('party_name')} ({cand.get('party_short')})
- Ikä: {cand.get('age') or 'Ei ilmoitettu'}, Koulutus: {cand.get('education') or 'Ei ilmoitettu'}
- Poliittinen kokemus: {cand.get('political_experience')}
- Vaalilupaukset: {promises}
-Miten korjaisi Helsinkiä: {cand.get('municipality_pitch') or 'Ei ilmoitettu'}
- Elämänarvot: {cand.get('life_values') or 'Ei ilmoitettu'}
- Numeerinen lähtötaso (Likert 1-5): X_num = {x_num:+.2f} (-1=vasemmisto, +1=oikeisto), Y_num = {y_num:+.2f} (-1=liberaali/vihreä GAL, +1=konservatiivi TAN)

AVOIMET PERUSTELUT VAALIKONEVÄITTÄMIIN:
{expl_block}

ARVIOINTIOHJEET:
1. `x_qualitative_score` [-1.0 .. +1.0]: Arvioi talouspoliittinen positio sanallisten perusteluiden sävyn, ehtojen ja painotusten perusteella (-1.0 = vahva julkinen sektori, verotuksen progressio, tulonsiirrot; +1.0 = menokuri, veronkevennykset, yksityiset palvelut ja markkinaehtoisuus).
2. `y_qualitative_score` [-1.0 .. +1.0]: Arvioi arvopoliittinen positio (-1.0 = arvoliberaali, kunnianhimoinen ilmastopolitiikka, lähiluonto, moniarvoisuus/GAL; +1.0 = arvokonservatiivi, perinteiset arvot, tiukka maahanmuuttopolitiikka, yksityisautoilu/kasvu ennen ympäristöä/TAN).
3. Tunnista mahdolliset ristiriidat tai vivahteet numerovastauksen ja sanallisen perustelun välillä (esim. vastaa numerolla keskelle 2 tai 4, mutta perustelee jyrkemmin tai varauksellisesti).
"""


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1.0, min=1.0, max=8.0),
)
def analyze_with_gemini(
    client: genai.Client,
    model_name: str,
    cand: Dict[str, Any],
    x_num: float,
    y_num: float,
) -> CandidateQualitativeProfile:
    """Kutsuu Gemini API:a pakotetulla CandidateQualitativeProfile JSON-skeemalla."""
    prompt = build_candidate_prompt(cand, x_num, y_num)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CandidateQualitativeProfile,
            temperature=0.2,
        ),
    )
    parsed = json.loads(response.text)
    parsed["candidate_id"] = int(cand["candidate_id"])
    return CandidateQualitativeProfile.model_validate(parsed)


# Sanastopohjainen laadullinen varamoottori, jota käytetään jos GEMINI_API_KEY puuttuu ympäristöstä
LEFT_KEYWORDS = (
    "julkiset palvelut", "peruspalvelut", "eriarvoisuus", "segregaatio", "pienitulois",
    "ryhmäkoko", "lähipalvelu", "verotus", "pääomatulo", "omatuotanto", "syrjäytym",
    "joukkoliikenne", "kohtuuhintainen asuminen", "sosiaalinen", "hyvinvointi", "maksuton",
)
RIGHT_KEYWORDS = (
    "veronkevennys", "menokuri", "kustannustehok", "yrittäj", "kilpailukyky", "yksityinen",
    "valinnanvapaus", "palveluseteli", "tehosta", "säästö", "velkaantumi", "markkina",
    "elinvoima", "veroprosentti", "keventää", "byrokratia", "keskustatunneli",
)
GAL_KEYWORDS = (
    "hiilineutraali", "ilmastonmuutos", "lähiluonto", "monimuotoisuus", "biodiversiteetti",
    "moniarvois", "yhdenvertaisuus", "pride", "ihmisoikeu", "kasvisruok", "joukkoliikenne",
    "pyöräily", "kaksikielisyys", "kotouttaminen", "suvaitsevaisuus", "avohakkuu",
)
TAN_KEYWORDS = (
    "kristilli", "perinne", "perinteis", "autoilij", "polttomoottori", "maahanmuutto",
    "kiintiöpakolais", "turvallisuus", "kansallinen", "veronmaksajien rahoilla",
    "ideologinen", "pakottaminen", "lihansyö", "kotihoito", "perhearvot",
)
HEDGING_WORDS = ("mutta", "toisaalta", "kuitenkin", "ehdolla", "tasapaino", "varauksella", "riippuu")


def analyze_qualitative_lexical(
    cand: Dict[str, Any],
    x_num: float,
    y_num: float,
) -> Tuple[CandidateQualitativeProfile, str]:
    """Laadullinen tekstianalyysi ehdokkaan avoimista perusteluista, sanavalinnoista ja vivahteista."""
    cid = int(cand["candidate_id"])
    explanations = cand.get("explanations_by_theme", [])
    all_texts = [item.get("explanation", "") for item in explanations]
    if cand.get("municipality_pitch"):
        all_texts.append(cand["municipality_pitch"])
    if cand.get("life_values"):
        all_texts.append(cand["life_values"])
    all_texts.extend(cand.get("election_promises", []))
    corpus = " \n ".join(all_texts).lower()

    # Lasketaan sanastopainotukset
    left_hits = sum(corpus.count(w) for w in LEFT_KEYWORDS)
    right_hits = sum(corpus.count(w) for w in RIGHT_KEYWORDS)
    gal_hits = sum(corpus.count(w) for w in GAL_KEYWORDS)
    tan_hits = sum(corpus.count(w) for w in TAN_KEYWORDS)
    hedge_hits = sum(corpus.count(w) for w in HEDGING_WORDS)

    # Tutkitaan perustelukohtaisia poikkeamia ja ehdollistuksia
    x_text_deltas: List[float] = []
    y_text_deltas: List[float] = []
    nuance_examples: List[str] = []
    theme_counts: Dict[str, int] = {}

    for item in explanations:
        qid = int(item.get("question_id", 0))
        ans = item.get("answer")
        expl = str(item.get("explanation", ""))
        expl_lower = expl.lower()
        cat = str(item.get("category", "Yleinen"))
        theme_counts[cat] = theme_counts.get(cat, 0) + len(expl)

        mapping = _coords.DEFAULT_QUESTION_MAPPINGS.get(qid)
        if mapping and ans in (1, 2, 3, 4, 5):
            num_score = _coords.scale_likert_answer(ans, mapping.polarity) or 0.0
            has_hedge = any(h in expl_lower for h in HEDGING_WORDS)
            is_long = len(expl) > 180

            # Jos ehdokas vastaa jyrkästi (1 tai 5) mutta tekstissä on vahva "mutta/toisaalta/tasapaino",
            # sanallinen perustelu on maltillisempi kuin numero.
            # Jos taas vastaa 2 tai 4, mutta käyttää voimakasta ideologista sanastoa ilman varauksia,
            # sanallinen perustelu on jyrkempi kuin numero.
            if mapping.axis == "X":
                lex_dir = (right_hits - left_hits) / max(1, right_hits + left_hits + 2)
                if abs(num_score) == 1.0 and has_hedge:
                    x_text_deltas.append(-0.22 * num_score + 0.15 * lex_dir)
                    if len(nuance_examples) < 2:
                        nuance_examples.append(
                            f"Kysymyksessä Q{qid} jyrkkä numerovastaus ({ans}), mutta perustelussa korostuu sovitteleva varaus."
                        )
                elif abs(num_score) == 0.5 and not has_hedge and is_long:
                    x_text_deltas.append(0.20 * np.sign(num_score) + 0.18 * lex_dir)
                else:
                    x_text_deltas.append(0.15 * lex_dir)
            else:
                lex_dir = (tan_hits - gal_hits) / max(1, tan_hits + gal_hits + 2)
                if abs(num_score) == 1.0 and has_hedge:
                    y_text_deltas.append(-0.22 * num_score + 0.15 * lex_dir)
                    if len(nuance_examples) < 2:
                        nuance_examples.append(
                            f"Arvokysymyksessä Q{qid} täysi numerovastaus ({ans}), jota sanallinen perustelu pehmentää moninäkökulmaisesti."
                        )
                elif abs(num_score) == 0.5 and not has_hedge and is_long:
                    y_text_deltas.append(0.20 * np.sign(num_score) + 0.18 * lex_dir)
                else:
                    y_text_deltas.append(0.15 * lex_dir)

    # Huomioidaan myös ehdokkaan oma ilmoitus vasemmisto-oikeisto ja liberaali-konservatiivi -akseleilla (-3..+3)
    self_lr = cand.get("self_reported_left_right")
    self_lc = cand.get("self_reported_lib_cons")
    self_x = float(self_lr) / 3.0 if isinstance(self_lr, (int, float)) else x_num
    self_y = float(self_lc) / 3.0 if isinstance(self_lc, (int, float)) else y_num

    norm_lex_x = ((right_hits - left_hits) / max(4.0, right_hits + left_hits + 3.0)) * 0.28
    norm_lex_y = ((tan_hits - gal_hits) / max(4.0, tan_hits + gal_hits + 3.0)) * 0.28

    lex_x_shift = norm_lex_x + (float(np.mean(x_text_deltas)) if x_text_deltas else 0.0)
    lex_y_shift = norm_lex_y + (float(np.mean(y_text_deltas)) if y_text_deltas else 0.0)

    x_qual = _coords.clamp_coordinate(0.78 * x_num + 0.14 * self_x + lex_x_shift)
    y_qual = _coords.clamp_coordinate(0.78 * y_num + 0.14 * self_y + lex_y_shift)

    # Poimitaan 3-5 keskeistä eduskuntavaaliteemaa tekstikorpus- ja vaaliteemapainojen perusteella
    theme_candidates: List[Tuple[str, int]] = [
        ("Valtiontalous ja verotus", corpus.count("vero") + corpus.count("velka") + corpus.count("talous") + corpus.count("säästö") + corpus.count("meno")),
        ("Ilmasto, metsät ja ympäristö", corpus.count("ilmasto") + corpus.count("hiilinielu") + corpus.count("metsä") + corpus.count("luonto") + corpus.count("päästö")),
        ("Sosiaali- ja terveyspalvelut", corpus.count("terveys") + corpus.count("terapia") + corpus.count("sote") + corpus.count("mielenterveys") + corpus.count("hoito")),
        ("Koulutus ja osaaminen", corpus.count("koulu") + corpus.count("opiskel") + corpus.count("lukukausimaksu") + corpus.count("yliopisto") + corpus.count("tutkimus")),
        ("Maahanmuutto ja työvoima", corpus.count("maahanmuutt") + corpus.count("pakolais") + corpus.count("työvoima") + corpus.count("saatavuusharkin") + corpus.count("kotout")),
        ("Työelämä ja sosiaaliturva", corpus.count("työttöm") + corpus.count("ansiosidonnai") + corpus.count("eläke") + corpus.count("tuki") + corpus.count("toimeentul")),
        ("Arvot, yhdenvertaisuus ja ihmisoikeudet", corpus.count("sukupuol") + corpus.count("yhdenvertai") + corpus.count("tasa-arvo") + corpus.count("kannabis") + corpus.count("turkis")),
        ("Liikenne ja pääkaupunkiseutu", corpus.count("ruuhkamaksu") + corpus.count("bensa") + corpus.count("autoil") + corpus.count("joukkoliikenne") + corpus.count("helsinki")),
        ("Turvallisuus ja ulkopolitiikka", corpus.count("turvallisuus") + corpus.count("kiina") + corpus.count("ahvenanmaa") + corpus.count("nato") + corpus.count("puolustus")),
    ]
    theme_candidates.sort(key=lambda t: t[1], reverse=True)
    focus_themes = [t[0] for t in theme_candidates if t[1] > 0][:4]
    if len(focus_themes) < 3:
        focus_themes = ["Valtiontalous ja palvelut", "Ilmasto ja ympäristö", "Koulutus ja hyvinvointi"]

    # Retorinen tyyli
    avg_len = sum(len(x.get("explanation", "")) for x in explanations) / max(1, len(explanations))
    if hedge_hits >= max(3, len(explanations) // 3) and avg_len > 140:
        rhetorical_style = "Pohdiskeleva ja moninäkökulmainen"
    elif avg_len > 200:
        rhetorical_style = "Perusteellinen asiantuntijatyyli"
    elif abs(x_qual) > 0.55 or abs(y_qual) > 0.55:
        rhetorical_style = "Ideologisesti profiloitunut ja linjakas"
    elif hedge_hits >= 2:
        rhetorical_style = "Pragmaattinen ja konsensushakuinen"
    else:
        rhetorical_style = "Suoraviivainen ja ratkaisukeskeinen"

    # Ristiriidat ja vivahteet
    shift_mag = float(np.hypot(x_qual - x_num, y_qual - y_num))
    if nuance_examples:
        contradictions = " ".join(nuance_examples)
    elif shift_mag > 0.14:
        dir_x = "oikeistolaisempaa" if x_qual > x_num else "vasemmistolaisempaa"
        dir_y = "konservatiivisempaa" if y_qual > y_num else "liberaalimpaa/vihreämpää"
        contradictions = (
            f"Sanallisissa perusteluissa korostuu numerovastauksia {dir_x} talousajattelua "
            f"ja {dir_y} arvopainotusta (siirtymä ||Δ|| = {shift_mag:.2f})."
        )
    else:
        contradictions = (
            "Sanalliset perustelut tukevat johdonmukaisesti annettuja numerovastauksia ilman merkittäviä sisäisiä ristiriitoja."
        )

    econ_label = (
        "selkeästi talousoikeistoon" if x_qual > 0.35
        else "maltilliseen keskusta-oikeistoon" if x_qual > 0.10
        else "selkeästi talousvasemmistoon" if x_qual < -0.35
        else "maltilliseen keskusta-vasemmistoon" if x_qual < -0.10
        else "talouspoliittiseen keskustaan"
    )
    val_label = (
        "vihreä-liberaaliin (GAL) päätyyn" if y_qual < -0.35
        else "maltillisen arvoliberaaliin suuntaan" if y_qual < -0.10
        else "arvokonservatiiviseen (TAN) päätyyn" if y_qual > 0.35
        else "maltillisen arvokonservatiiviseen suuntaan" if y_qual > 0.10
        else "arvopoliittiseen keskustaan"
    )

    summary = (
        f"{cand.get('full_name')} ({cand.get('party_short')}) sijoittuu avoimien perusteluidensa perusteella {econ_label} "
        f"(X_qual={x_qual:+.2f}) ja {val_label} (Y_qual={y_qual:+.2f}). "
        f"Vastauksissa korostuvat erityisesti teemat {', '.join(focus_themes[:3]).lower()}, ja retorisesti ehdokas on {rhetorical_style.lower()}."
    )

    profile = CandidateQualitativeProfile(
        candidate_id=cid,
        x_qualitative_score=round(x_qual, 4),
        y_qualitative_score=round(y_qual, 4),
        helsinki_focus_themes=focus_themes,
        rhetorical_style=rhetorical_style,
        contradictions_or_nuances=contradictions,
        qualitative_summary=summary,
    )
    return profile, "lexical_qualitative"


def run_qualitative_analysis(
    limit: Optional[int] = None,
    force_refresh: bool = False,
    sleep_seconds: float = 0.2,
) -> Dict[str, int]:
    """Suorittaa laadullisen analyysin kaikille ehdokkaille välimuistia (`data/llm_cache/`) hyödyntäen."""
    LLM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    enriched_path = PROCESSED_DIR / "candidates_enriched.json"
    if not enriched_path.exists():
        raise FileNotFoundError(f"Tiedostoa {enriched_path} ei löydy. Aja ensin 02_external_enrich.py.")

    with enriched_path.open("r", encoding="utf-8") as f:
        candidates: List[Dict[str, Any]] = json.load(f)

    if limit is not None and limit > 0:
        candidates = candidates[:limit]

    api_key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    client = genai.Client(api_key=api_key) if api_key else None

    if client:
        logger.info("GEMINI_API_KEY löydetty — käytetään Gemini-mallia (%s) Structured Outputs -skeemalla.", model_name)
    else:
        logger.info(
            "GEMINI_API_KEY ei ole asetettu — käytetään paikallista sanasto- ja vivahdeanalyysia (tulokset tallennetaan data/llm_cache/-kansioon)."
        )

    stats = {"cached": 0, "no_explanations": 0, "gemini_analyzed": 0, "lexical_analyzed": 0}

    for idx, cand in enumerate(candidates, start=1):
        cid = int(cand["candidate_id"])
        cache_path = LLM_CACHE_DIR / f"{cid}.json"

        explanations = cand.get("explanations_by_theme", [])
        if not explanations:
            stats["no_explanations"] += 1
            continue

        if cache_path.exists() and not force_refresh:
            try:
                with cache_path.open("r", encoding="utf-8") as cf:
                    cached_obj = json.load(cf)
                # Jos API-avain on nyt käytössä ja välimuistissa on vain lexical, voidaan haluttaessa säilyttää välimuisti idempotentisti
                if cached_obj.get("candidate_id") == cid:
                    stats["cached"] += 1
                    continue
            except Exception:
                pass

        x_num, y_num, _, _ = _coords.compute_numerical_coordinates(cand.get("answers", {}))

        if client is not None:
            try:
                profile = analyze_with_gemini(client, model_name, cand, x_num, y_num)
                source = "gemini_api"
                stats["gemini_analyzed"] += 1
                time.sleep(sleep_seconds)
            except Exception as exc:
                logger.warning("Gemini API -kutsu epäonnistui ehdokkaalle %s (%s), käytetään paikallista analyysia.", cid, exc)
                profile, source = analyze_qualitative_lexical(cand, x_num, y_num)
                stats["lexical_analyzed"] += 1
        else:
            profile, source = analyze_qualitative_lexical(cand, x_num, y_num)
            stats["lexical_analyzed"] += 1

        payload = profile.model_dump()
        payload["analysis_source"] = source
        with cache_path.open("w", encoding="utf-8") as out_f:
            json.dump(payload, out_f, ensure_ascii=False, indent=2)

    logger.info("Vaihe 3b valmis: %s", stats)
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Laadullinen analyysi ehdokkaiden avoimista perusteluista.")
    parser.add_argument("--limit", type=int, default=None, help="Käsiteltävien ehdokkaiden enimmäismäärä.")
    parser.add_argument("--force", action="store_true", help="Ohita välimuisti ja analysoi uudelleen.")
    args = parser.parse_args()
    run_qualitative_analysis(limit=args.limit, force_refresh=args.force)


if __name__ == "__main__":
    main()
