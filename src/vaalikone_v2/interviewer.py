"""Adaptiivinen 2 jatkokysymyksen haastattelumoottori (Malli A) neutraaleilla suojakaiteilla."""

from __future__ import annotations

import json
import logging
import os
from typing import List, Literal, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from .questions import CoreQuestion, LIKERT_6_LABELS, QUESTIONS_BY_ID

load_dotenv()
logger = logging.getLogger(__name__)


class _GeminiFollowupPayload(BaseModel):
    """Gemini structured output -skeema ilman kokonaisluku-enumia."""

    question_text: str = Field(
        ...,
        min_length=15,
        max_length=320,
        description="Ytimekäs, täysin neutraali suomenkielinen jatkokysymys (1–2 lausetta, ei moralisointia).",
    )
    internal_probe_goal: str = Field(
        ...,
        description="Lyhyt sisäinen kuvaus siitä, mitä nyanssia tai kipurajaa kysymys selvittää (auditointia varten).",
    )


class FollowupQuestion(BaseModel):
    """Kielimallin generoima jäsennelty jatkokysymys."""

    step: int = Field(..., ge=1, le=2, description="1 = konkretia & hintalappu, 2 = vastanäkökulman stressitesti.")
    followup_type: Literal["mechanism_tradeoff", "steelman_stress_test"]
    question_text: str = Field(
        ...,
        min_length=15,
        max_length=320,
        description="Ytimekäs, täysin neutraali suomenkielinen jatkokysymys (1–2 lausetta, ei moralisointia).",
    )
    internal_probe_goal: str = Field(
        ...,
        description="Lyhyt sisäinen kuvaus siitä, mitä nyanssia tai kipurajaa kysymys selvittää (auditointia varten).",
    )
    source: Literal["llm", "fallback"] = Field(
        default="llm",
        description="Käytettiinkö live-kielimallia vai determinististä varakysymystä.",
    )


class QuestionResponseRecord(BaseModel):
    """Yhden pääväitteen koko 3-vaiheinen haastatteluketju."""

    question_id: str
    likert_answer: int = Field(..., ge=1, le=6)
    initial_explanation: str = ""
    followup_1_question: str = ""
    followup_1_answer: str = ""
    followup_2_question: str = ""
    followup_2_answer: str = ""
    is_priority_theme: bool = False


NEUTRAL_INTERVIEWER_SYSTEM_PROMPT = """Olet puolueeton, asiallinen suomalainen vaalikonehaastattelija.
Tehtäväsi on esittää vastaajalle (ehdokkaalle tai äänestäjälle) täsmälleen YKSI lyhyt, neutraali jatkokysymys.

EHDOTTOMAT SÄÄNNÖT:
1. Älä koskaan moralisoi, kehu, väittele vastaan tai paljasta omaa poliittista kantaasi.
2. Käytä täsmälleen samaa arvostavaa ja neutraalia sävyä riippumatta siitä, onko vastaaja oikealla, vasemmalla, liberaali tai konservatiivi.
3. Enintään 2 lausetta (max ~35 sanaa). Kysymys ei saa sisältää ladattuja tai johdattelevia adjektiiveja.
4. Viittaa luontevasti vastaajan äskeiseen vastaukseen — älä toista yleistä kysymystä jos vastaaja jo vastasi siihen.
5. Älä koskaan arvaile tai mainitse vastaajan puoluetta tai nimeä.
"""


def _build_followup_prompt(
    question: CoreQuestion,
    step: Literal[1, 2],
    likert_answer: int,
    initial_explanation: str,
    followup_1_question: str = "",
    followup_1_answer: str = "",
) -> str:
    label = LIKERT_6_LABELS.get(likert_answer, str(likert_answer))
    if step == 1:
        goal = (
            "Esitä JATKOKYSYMYS 1 (mechanism_tradeoff): Pyydä konkreettista toteutusmekanismia, "
            "priorisointia tai hintalappua (esim. mistä raha otetaan, mihin raja vedetään, mikä konkreettinen keino ensin)."
        )
        prev_block = ""
    else:
        goal = (
            "Esitä JATKOKYSYMYS 2 (steelman_stress_test): Esitä neutraalisti ja rakentavasti vahvin "
            "asiallinen vastanäkökulma tai reunaehto vastaajan kannalle, ja kysy missä hänen kipurajansa menee."
        )
        prev_block = (
            f"\nJatkokysymys 1: \"{followup_1_question}\"\n"
            f"Vastaajan vastaus 1: \"{followup_1_answer or '(ei vastausta)'}\"\n"
        )

    return f"""PÄÄVÄITE ({question.id}, {question.subdimension}):
"{question.statement}"
Keskeinen jännite: {question.tradeoff_hint}

VASTAAJAN NUMEERINEN VALINTA (1–6): {label}
VASTAAJAN PERUSTELU: "{initial_explanation or '(ei vapaata perustelua)'}"
{prev_block}
TEHTÄVÄ:
{goal}
"""


def _get_gemini_client() -> Optional[genai.Client]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


def generate_followup(
    question_id: str,
    step: Literal[1, 2],
    likert_answer: int,
    initial_explanation: str = "",
    followup_1_question: str = "",
    followup_1_answer: str = "",
    use_llm: bool = True,
    model_name: Optional[str] = None,
) -> FollowupQuestion:
    """Generoi joko 1. tai 2. adaptiivisen jatkokysymyksen Gemini API:lla tai varakysymyksellä."""
    if question_id not in QUESTIONS_BY_ID:
        raise ValueError(f"Tuntematon kysymys-ID: {question_id}")
    question = QUESTIONS_BY_ID[question_id]
    expected_type: Literal["mechanism_tradeoff", "steelman_stress_test"] = (
        "mechanism_tradeoff" if step == 1 else "steelman_stress_test"
    )

    client = _get_gemini_client() if use_llm else None
    active_model = model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

    if client is not None:
        prompt = _build_followup_prompt(
            question=question,
            step=step,
            likert_answer=likert_answer,
            initial_explanation=initial_explanation,
            followup_1_question=followup_1_question,
            followup_1_answer=followup_1_answer,
        )
        try:
            resp = client.models.generate_content(
                model=active_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=NEUTRAL_INTERVIEWER_SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=_GeminiFollowupPayload,
                    temperature=0.3,
                ),
            )
            parsed = json.loads(resp.text)
            return FollowupQuestion(
                step=step,
                followup_type=expected_type,
                question_text=parsed["question_text"],
                internal_probe_goal=parsed["internal_probe_goal"],
                source="llm",
            )
        except Exception as exc:
            logger.warning("Jatkokysymyksen LLM-generointi epäonnistui (%s), käytetään varakysymystä.", exc)

    # Laadukas deterministinen varakysymys (toimii myös ilman API-avainta tai kiintiön täyttyessä)
    fallback_text = question.fallback_followup_1 if step == 1 else question.fallback_followup_2
    probe_goal = (
        f"Konkretia ja priorisointi teemassa {question.subdimension}"
        if step == 1
        else f"Vastanäkökulman ja kipurajan testaus teemassa {question.subdimension}"
    )
    return FollowupQuestion(
        step=step,
        followup_type=expected_type,
        question_text=fallback_text,
        internal_probe_goal=probe_goal,
        source="fallback",
    )
