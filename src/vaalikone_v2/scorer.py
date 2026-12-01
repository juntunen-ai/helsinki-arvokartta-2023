"""Sokea rubriikkipohjainen pisteytys- ja koordinaattimoottori (Vaalikone 2.0).

Tärkein oikeudenmukaisuustakuu (Blind Scoring):
- Pisteytysfunktio `build_blind_transcript()` ja `score_interview_blind()` EIVÄT ota
  vastaan eivätkä välitä kielimallille vastaajan nimeä, puoluetta, vaalipiiriä tai
  mitään tunnistetietoa. Identtiset vastaukset tuottavat täsmälleen saman pisteytyksen
  riippumatta siitä, minkä puolueen ehdokkaasta on kyse.
"""

from __future__ import annotations

import json
import logging
import math
import os
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from .interviewer import QuestionResponseRecord
from .questions import (
    CORE_QUESTIONS_MALLI_A,
    LIKERT_6_LABELS,
    QUESTIONS_BY_ID,
    compute_numerical_v2,
    scale_likert_6,
)

load_dotenv()
logger = logging.getLogger(__name__)


class QuestionRubricScore(BaseModel):
    """Sokean arvioijan pisteytys yhdelle pääväitteelle ja sen kahdelle jatkokysymykselle."""

    question_id: str
    axis: str  # "X" tai "Y"
    qualitative_score: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description="Rubriikkipohjainen arvio välillä [-1.0, +1.0] (X: -1 vasemmisto..+1 oikeisto; Y: -1 liberaali..+1 konservatiivi).",
    )
    concreteness: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Kuinka konkreettisesti vastaaja nimesi keinoja, hintalappuja tai rajoja (0 = välttelevä, 100 = erittäin konkreettinen).",
    )
    consistency_with_number: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Kuinka johdonmukaisesti avoimet vastaukset tukevat 1–6-numerovalintaa.",
    )
    uncertainty: float = Field(
        ...,
        ge=0.0,
        le=0.6,
        description="Arvioinnin epävarmuus (0.05 = kristallinkirkas linja, 0.45 = välttelevä tai ristiriitainen).",
    )
    supporting_quote: str = Field(
        ...,
        description="Suora lyhyt lainaus vastaajan tekstistä, joka perustelee annetun pisteen.",
    )
    rationale: str = Field(
        ...,
        description="1–2 lauseen puolueeton perustelu pisteytykselle.",
    )


class BlindLLMOutput(BaseModel):
    """Kielimallin sokean arvioinnin kokonaispalaute."""

    question_scores: List[QuestionRubricScore]
    rhetorical_style: str = Field(..., description="Esim. 'Konkreettinen reformisti', 'Varovainen konsensushakija', 'Periaatteellinen ideologi'.")
    nuances_and_tensions: str = Field(..., description="Keskeiset kipurajat, jännitteet tai numeron ja tekstin väliset vivahteet.")
    qualitative_summary: str = Field(..., description="Tiivis 2–3 lauseen puolueeton profiilikuvaus ilman puolue- tai nimiarvausta.")


class BlindCandidateAssessment(BaseModel):
    """Lopullinen sijoitus- ja laatuprofiili nelikentälle."""

    x_num: float
    y_num: float
    x_qual: float
    y_qual: float
    x_total: float
    y_total: float
    alpha: float
    shift_distance: float
    uncertainty_radius: float
    concreteness_score: float
    consistency_score: float
    rhetorical_style: str
    nuances_and_tensions: str
    qualitative_summary: str
    question_scores: List[QuestionRubricScore]
    scoring_source: str  # "gemini_blind" tai "lexical_blind"


BLIND_SCORER_SYSTEM_PROMPT = """Olet puolueeton, tiukasti ankkuroitua rubriikkia noudattava politiikan tutkija.
Saat analysoitavaksesi ANONYYMIN vastaajan 3-vaiheisen haastattelun (pääväite + 2 jatkokysymystä).
Et tiedä vastaajan nimeä etkä puoluetta — ÄLÄ arvaile niitä.

ARVIOINTISÄÄNNÖT:
1. Arvioi jokainen vastattu kysymys erikseen asteikolla [-1.0, +1.0] annetun rubriikin ääripäiden mukaisesti:
   - Talousakseli (X): -1.0 = vahva talousvasemmisto, +1.0 = vahva talousoikeisto.
   - Arvoakseli (Y): -1.0 = vahva arvoliberaali / vihreä (GAL), +1.0 = vahva arvokonservatiivi (TAN).
2. Älä kopioi numerovalintaa sokeasti: jos vastaaja valitsi 6/6 mutta vesitti kantansa jatkokysymyksissä ("toisaalta en leikkaisi mistään"), siirrä `qualitative_score` lähemmäs keskustaa ja alenna `consistency_with_number`-arvoa.
3. Arvioi `concreteness` (0–100): nimeääkö vastaaja todellisia keinoja, rajoja ja vaihtoehtoiskustannuksia, vai puhuuko ympäripyöreästi?
4. Poimi jokaiselle kysymykselle lyhyt suora `supporting_quote` vastaajan tekstistä.
5. Säilytä ehdoton neutraalius: älä arvota yhtäkään poliittista kantaa paremmaksi kuin toista.
"""


def build_blind_transcript(records: List[QuestionResponseRecord]) -> str:
    """Rakentaa täysin anonymisoidun haastattelutranskriptin (ei nimeä, puoluetta tai ID:tä)."""
    blocks: List[str] = []
    for rec in records:
        q = QUESTIONS_BY_ID.get(rec.question_id)
        if q is None:
            continue
        label = LIKERT_6_LABELS.get(rec.likert_answer, str(rec.likert_answer))
        blocks.append(
            f"### {q.id} [{q.axis}-akseli · {q.subdimension}]\n"
            f"Väite: \"{q.statement}\"\n"
            f"Rubriikki (-1.0): {q.rubric_negative_pole}\n"
            f"Rubriikki (+1.0): {q.rubric_positive_pole}\n"
            f"Numerovalinta (1–6): {label}\n"
            f"Alkuperäinen perustelu: \"{rec.initial_explanation.strip() or '(ei tekstiä)'}\"\n"
            f"Jatkokysymys 1: \"{rec.followup_1_question.strip() or '(ei esitetty)'}\"\n"
            f"Vastaus 1: \"{rec.followup_1_answer.strip() or '(ei vastausta)'}\"\n"
            f"Jatkokysymys 2: \"{rec.followup_2_question.strip() or '(ei esitetty)'}\"\n"
            f"Vastaus 2: \"{rec.followup_2_answer.strip() or '(ei vastausta)'}\"\n"
        )
    return "\n".join(blocks)


# Deterministinen sokea varapisteytys (toimii ilman API-avainta / kiintiön ylittyessä)
_LEFT_CUES = (
    "veronkorot", "progressi", "omatuotanto", "yleissitov", "ammattiliit", "perusturva",
    "tuloero", "julkinen palvelu", "köyhyy", "monopoli", "maataloustu", "maksutonta", "verorahoittei",
)
_RIGHT_CUES = (
    "menoleikkau", "leikkaa", "veronkevenny", "yksityinen", "palveluseteli", "paikallinen sopi",
    "kannustinlouk", "markkinaehtoi", "karsia", "kilpailukyky", "lisenssijärjestelm", "purkaa",
    "elinkeinovapau", "lukukausimaksu", "yritystuk",
)
_LIB_CUES = (
    "ilmastotoim", "hiilinielu", "yksilönvapau", "itsemääräämisoikeu", "ihmisoikeu", "moniarvois",
    "käyttöhuone", "työperäinen maahanmuut", "englanni", "vähemmistö", "eu-yhteistyö",
    "vesistö", "vaelluskala", "saastuttaja maksaa", "ulkoishaitta", "ennallista", "monimuotoisuu",
    "yksityisyyden suoja", "eutanasia", "päästökauppa",
)
_CONS_CUES = (
    "perinteis", "kovempia rangaistuk", "kuri", "rajoittaa maahanmuut", "kansalaisuuden ehto",
    "kansallinen itsemääräämisoikeu", "suvereniteet", "autoil", "metsätalou", "tiukka päihde",
    "valvontavaltuu", "tiedonhankin", "säätövoima", "kaivostoimin",
)
_HEDGE_CUES = ("toisaalta", "riippuu", "ehkä", "tapauskohtaisesti", "tasapaino", "ei yksiselittei", "sekä että", "molempia")
_CONCRETE_CUES = ("prosentti", "miljoon", "miljard", "euro", "esimerkiksi", "ensimmäisenä", "kipuraja", "konkreettisesti", "laki", "veropohja", "kiintiö", "porrast", "haittavero", "ohitusuoma", "lisenssi")


def _score_lexical_blind(records: List[QuestionResponseRecord]) -> BlindLLMOutput:
    q_scores: List[QuestionRubricScore] = []
    for rec in records:
        q = QUESTIONS_BY_ID.get(rec.question_id)
        if q is None:
            continue
        num_sc = scale_likert_6(rec.likert_answer, q.polarity) or 0.0
        combined = " ".join(
            t.strip() for t in (rec.initial_explanation, rec.followup_1_answer, rec.followup_2_answer) if t and t.strip()
        )
        low = combined.lower()
        word_count = len(combined.split())

        if q.axis == "X":
            pos_hits = sum(low.count(w) for w in _RIGHT_CUES)
            neg_hits = sum(low.count(w) for w in _LEFT_CUES)
        else:
            pos_hits = sum(low.count(w) for w in _CONS_CUES)
            neg_hits = sum(low.count(w) for w in _LIB_CUES)

        hedge_hits = sum(low.count(w) for w in _HEDGE_CUES)
        concrete_hits = sum(low.count(w) for w in _CONCRETE_CUES)

        if word_count == 0:
            qual_sc = num_sc
            concreteness = 15.0
            consistency = 80.0
            uncertainty = 0.40
            quote = "(ei sanallista perustelua)"
            rationale = "Vastaaja ei antanut sanallisia perusteluita; arvio nojaa numerovalintaan korkeammalla epävarmuudella."
        else:
            lex_dir = (pos_hits - neg_hits) / max(2.0, pos_hits + neg_hits + 1.5)
            # Jos numero on jyrkkä (1 tai 6) mutta tekstissä on paljon varauksia, pehmennetään hieman kohti keskustaa
            hedge_pull = -0.14 * math.copysign(1.0, num_sc) if (abs(num_sc) >= 0.8 and hedge_hits >= 2) else 0.0
            qual_sc = max(-1.0, min(1.0, round(0.78 * num_sc + 0.22 * lex_dir + hedge_pull, 4)))
            concreteness = min(100.0, round(32.0 + min(40.0, word_count * 0.55) + min(28.0, concrete_hits * 9.0), 1))
            diff = abs(qual_sc - num_sc)
            consistency = max(25.0, min(100.0, round(96.0 - diff * 75.0, 1)))
            uncertainty = max(0.06, min(0.45, round(0.32 - min(0.20, word_count / 350.0) + diff * 0.18, 3)))
            first_sent = combined.split(".")[0].strip()
            quote = (first_sent[:140] + "…") if len(first_sent) > 140 else first_sent
            rationale = (
                f"Sanalliset perustelut ({word_count} sanaa) tukevat "
                f"{'johdonmukaisesti' if diff < 0.15 else 'osittain varauksellisesti'} numerovalintaa ({rec.likert_answer}/6)."
            )

        q_scores.append(
            QuestionRubricScore(
                question_id=q.id,
                axis=q.axis,
                qualitative_score=qual_sc,
                concreteness=concreteness,
                consistency_with_number=consistency,
                uncertainty=uncertainty,
                supporting_quote=quote,
                rationale=rationale,
            )
        )

    avg_conc = sum(s.concreteness for s in q_scores) / max(1, len(q_scores))
    avg_cons = sum(s.consistency_with_number for s in q_scores) / max(1, len(q_scores))
    style = (
        "Konkreettinen ja linjakas" if avg_conc >= 68 and avg_cons >= 82
        else "Pohdiskeleva ja moninäkökulmainen" if avg_conc >= 55
        else "Yleisluontoinen ja varovainen"
    )
    nuances = (
        "Jatkokysymykset tarkensivat vastaajan prioriteetteja ilman merkittäviä sisäisiä ristiriitoja."
        if avg_cons >= 82
        else "Jatkokysymyksissä ilmeni selkeitä reunaehtoja ja varauksia suhteessa alkuperäisiin numerovalintoihin."
    )
    summary = (
        f"Sokeassa arvioinnissa vastaajan keskimääräinen konkretiataso oli {avg_conc:.0f}/100 "
        f"ja johdonmukaisuus numerovalintojen kanssa {avg_cons:.0f}/100. "
        f"Retorinen tyyli arvioitiin luokkaan '{style}'."
    )
    return BlindLLMOutput(
        question_scores=q_scores,
        rhetorical_style=style,
        nuances_and_tensions=nuances,
        qualitative_summary=summary,
    )


def score_interview_blind(
    records: List[QuestionResponseRecord],
    alpha: float = 0.5,
    use_llm: bool = True,
    model_name: Optional[str] = None,
) -> BlindCandidateAssessment:
    """Pisteyttää haastattelun täysin sokeasti ja laskee yhdistetyn nelikenttäsijoituksen."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha tulee olla välillä [0.0, 1.0], saatiin: {alpha}")

    num_answers = {r.question_id: r.likert_answer for r in records}
    num_res = compute_numerical_v2(num_answers)
    x_num, y_num = num_res["x_num"], num_res["y_num"]

    api_key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip()
    active_model = model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    blind_out: Optional[BlindLLMOutput] = None
    source = "lexical_blind"

    if use_llm and api_key and records:
        transcript = build_blind_transcript(records)
        try:
            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(
                model=active_model,
                contents=transcript,
                config=types.GenerateContentConfig(
                    system_instruction=BLIND_SCORER_SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=BlindLLMOutput,
                    temperature=0.0,
                ),
            )
            blind_out = BlindLLMOutput.model_validate(json.loads(resp.text))
            source = "gemini_blind"
        except Exception as exc:
            logger.warning("Sokea Gemini-pisteytys epäonnistui (%s), käytetään paikallista sokeaa rubriikkimoottoria.", exc)

    if blind_out is None:
        blind_out = _score_lexical_blind(records)
        source = "lexical_blind"

    # Aggregoidaan akselipisteet painoilla
    x_q_num, x_q_den = 0.0, 0.0
    y_q_num, y_q_den = 0.0, 0.0
    for qs in blind_out.question_scores:
        q = QUESTIONS_BY_ID.get(qs.question_id)
        if q is None:
            continue
        if q.axis == "X":
            x_q_num += qs.qualitative_score * q.weight
            x_q_den += q.weight
        else:
            y_q_num += qs.qualitative_score * q.weight
            y_q_den += q.weight

    x_qual = max(-1.0, min(1.0, round(x_q_num / x_q_den, 4))) if x_q_den else x_num
    y_qual = max(-1.0, min(1.0, round(y_q_num / y_q_den, 4))) if y_q_den else y_num

    x_total = max(-1.0, min(1.0, round(alpha * x_num + (1.0 - alpha) * x_qual, 4)))
    y_total = max(-1.0, min(1.0, round(alpha * y_num + (1.0 - alpha) * y_qual, 4)))
    shift_dist = round(math.hypot(x_qual - x_num, y_qual - y_num), 4)

    q_scores = blind_out.question_scores
    avg_unc = round(sum(s.uncertainty for s in q_scores) / max(1, len(q_scores)), 4)
    avg_conc = round(sum(s.concreteness for s in q_scores) / max(1, len(q_scores)), 1)
    avg_cons = round(sum(s.consistency_with_number for s in q_scores) / max(1, len(q_scores)), 1)

    return BlindCandidateAssessment(
        x_num=x_num,
        y_num=y_num,
        x_qual=x_qual,
        y_qual=y_qual,
        x_total=x_total,
        y_total=y_total,
        alpha=alpha,
        shift_distance=shift_dist,
        uncertainty_radius=avg_unc,
        concreteness_score=avg_conc,
        consistency_score=avg_cons,
        rhetorical_style=blind_out.rhetorical_style,
        nuances_and_tensions=blind_out.nuances_and_tensions,
        qualitative_summary=blind_out.qualitative_summary,
        question_scores=q_scores,
        scoring_source=source,
    )
