"""Vaihe 1 – Interaktiivinen MVP-prototyyppi: Vaalikone 2.0 (Malli A: 20 kysymystä × 2 jatkokysymystä).

Käynnistys:
    .venv/bin/streamlit run src/vaalikone_v2/prototype_app.py --server.port 8503
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vaalikone_v2.interviewer import QuestionResponseRecord, generate_followup
from src.vaalikone_v2.questions import CORE_QUESTIONS_MALLI_A, LIKERT_6_LABELS
from src.vaalikone_v2.scorer import BlindCandidateAssessment, score_interview_blind

PARQUET_2023 = PROJECT_ROOT / "data" / "processed" / "helsinki_analyzed.parquet"

st.set_page_config(
    page_title="Vaalikone 2.0 – Adaptiivinen LLM-haastattelu (Malli A)",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_2023_reference() -> pd.DataFrame:
    if not PARQUET_2023.exists():
        return pd.DataFrame()
    return pd.read_parquet(PARQUET_2023)


def init_session_state() -> None:
    if "v2_records" not in st.session_state:
        st.session_state["v2_records"] = {}
    if "v2_q_idx" not in st.session_state:
        st.session_state["v2_q_idx"] = 0
    if "v2_assessment" not in st.session_state:
        st.session_state["v2_assessment"] = None


def build_result_compass(assessment: BlindCandidateAssessment, ref_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_hline(y=0.0, line_width=1.4, line_color="rgba(100,116,139,0.45)")
    fig.add_vline(x=0.0, line_width=1.4, line_color="rgba(100,116,139,0.45)")

    for x, y, txt, xa, ya in [
        (-1.04, 1.04, "↖ Vasemmisto · Konservatiivi", "left", "top"),
        (1.04, 1.04, "Oikeisto · Konservatiivi ↗", "right", "top"),
        (-1.04, -1.04, "↙ Vasemmisto · Liberaali", "left", "bottom"),
        (1.04, -1.04, "Oikeisto · Liberaali ↘", "right", "bottom"),
    ]:
        fig.add_annotation(
            x=x, y=y, text=txt, showarrow=False,
            font=dict(size=11, color="#475569"), bgcolor="rgba(248,250,252,0.85)",
            xanchor=xa, yanchor=ya,
        )

    if not ref_df.empty:
        major = ["KOK", "VIHR", "SDP", "VAS", "PS", "RKP", "KESK", "KD", "LIIK", "LIB"]
        sub_ref = ref_df[ref_df["party_short"].isin(major)]
        for party in major:
            grp = sub_ref[sub_ref["party_short"] == party]
            if grp.empty:
                continue
            color = str(grp["party_color"].iloc[0])
            fig.add_trace(
                go.Scatter(
                    x=grp["x_total"], y=grp["y_total"], mode="markers",
                    name=party, opacity=0.32,
                    marker=dict(size=7, color=color),
                    text=grp["full_name"],
                    hovertemplate="<b>%{text}</b> (" + party + ")<br>X=%{x:+.2f}, Y=%{y:+.2f}<extra></extra>",
                )
            )

    # Epävarmuusympyrä vastaajan ympärille
    theta = np.linspace(0, 2 * np.pi, 60)
    r = assessment.uncertainty_radius
    fig.add_trace(
        go.Scatter(
            x=np.clip(assessment.x_total + r * np.cos(theta), -1, 1),
            y=np.clip(assessment.y_total + r * np.sin(theta), -1, 1),
            mode="lines", fill="toself",
            fillcolor="rgba(239, 68, 68, 0.14)",
            line=dict(color="rgba(239, 68, 68, 0.6)", width=1.5, dash="dot"),
            name=f"Epävarmuussäde (±{r:.2f})", hoverinfo="skip",
        )
    )

    # Siirtymävektori numeerinen -> laadullinen
    if assessment.shift_distance >= 0.02:
        fig.add_annotation(
            x=assessment.x_qual, y=assessment.y_qual,
            ax=assessment.x_num, ay=assessment.y_num,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=2, arrowwidth=2.4, arrowcolor="#111827",
        )

    fig.add_trace(
        go.Scatter(
            x=[assessment.x_total], y=[assessment.y_total],
            mode="markers+text",
            marker=dict(size=18, color="#EF4444", symbol="star", line=dict(width=2, color="#111827")),
            text=["Sinun sijaintisi"], textposition="top center",
            textfont=dict(size=12, color="#0F172A"),
            name="Sinun profiilisi (Vaalikone 2.0)",
        )
    )

    fig.update_layout(
        height=600,
        margin=dict(l=60, r=20, t=24, b=80),
        plot_bgcolor="#F8FAFC",
        paper_bgcolor="#FFFFFF",
        xaxis=dict(title="◄ Vasemmisto (-1) · TALOUS (X) · Oikeisto (+1) ►", range=[-1.08, 1.08], dtick=0.5, constrain="domain"),
        yaxis=dict(title="◄ Liberaali (-1) · ARVOT (Y) · Konservatiivi (+1) ►", range=[-1.08, 1.08], dtick=0.5, scaleanchor="x", scaleratio=1.0, constrain="domain"),
        legend=dict(orientation="h", y=-0.16, x=0.5, xanchor="center"),
    )
    return fig


def main() -> None:
    init_session_state()

    st.markdown(
        "<h1 style='margin:0 0 0.2rem; font-size:1.55rem;'>Vaalikone 2.0 – Hybridi kielimallihaastattelu (Malli A · Vaihe 1 prototyyppi)</h1>",
        unsafe_allow_html=True,
    )
    st.caption(
        "20 ortogonaalista trade-off-kysymystä (10 Talous + 10 Arvot, ml. vesistönsuojelu ja vaelluskalavesistöt, 1–6-asteikko) × 2 jatkokysymystä + sokea rubriikkipisteytys."
    )
    st.info(
        "**Miten jatkokysymykset toimivat?** Jokaisessa 20 pääkysymyksessä käytetään tasapuolista hybridimallia:\n"
        "- **Jatkokysymys 1 (vakioitu – sama kaikille):** Täsmälleen sama, ennalta lukittu jatkokysymys esitetään kaikille ehdokkaille ja äänestäjille tasapuolisuuden ja suoran vertailukelpoisuuden takaamiseksi.\n"
        "- **Jatkokysymys 2 (adaptiivinen – perustuu vastaukseesi):** Kielimalli räätälöi neutraalin jatkokysymyksen oman numerovalintasi, perustelusi ja 1. jatkovastauksesi pohjalta kipurajan ja nyanssien selvittämiseksi.\n"
        "- **Sokea pisteytys:** Kielimalli arvioi vastaukset rubriikin mukaan näkemättä vastaajan nimeä tai puoluetta."
    )

    with st.sidebar:
        st.header("Asetukset")
        role_mode = st.radio("Rooli:", ["Ehdokas", "Äänestäjä"], horizontal=True)
        use_llm = st.checkbox("Käytä live Gemini API:a 2. jatkokysymyksessä & pisteytyksessä", value=True)
        alpha = st.slider("Numeerisen vastauksen paino (α):", 0.0, 1.0, 0.5, 0.05)

        answered_ids = list(st.session_state["v2_records"].keys())
        st.divider()
        st.metric("Vastattuja pääkysymyksiä", f"{len(answered_ids)} / {len(CORE_QUESTIONS_MALLI_A)}")
        if answered_ids:
            if st.button("Laske sokea nelikenttäsijoitus", type="primary", width="stretch"):
                recs = list(st.session_state["v2_records"].values())
                with st.spinner("Suoritetaan sokea rubriikkipisteytys (ilman nimeä tai puoluetta)..."):
                    st.session_state["v2_assessment"] = score_interview_blind(recs, alpha=alpha, use_llm=use_llm)
        if st.button("Aloita alusta", width="stretch"):
            st.session_state["v2_records"] = {}
            st.session_state["v2_q_idx"] = 0
            st.session_state["v2_assessment"] = None
            for k in [k for k in st.session_state.keys() if k.startswith(("f2_q_", "f2_src_"))]:
                del st.session_state[k]
            st.rerun()

    tab_interview, tab_all_questions = st.tabs([
        "💬 Haastattelu (20 kysymystä)",
        "📋 Kaikki 20 pääkysymystä",
    ])

    with tab_all_questions:
        st.subheader("Kaikki 20 pääkysymystä (luettavissa ilman vastaamista)")
        st.caption(
            "Alta näet kaikki 10 talousakselin (X) ja 10 arvoakselin (Y) pääväitettä. "
            "Jatkokysymyksiä ei listata tässä näkymässä — ne esitetään vasta haastattelun yhteydessä."
        )
        col_x, col_y = st.columns(2)
        x_qs = [item for item in CORE_QUESTIONS_MALLI_A if item.axis == "X"]
        y_qs = [item for item in CORE_QUESTIONS_MALLI_A if item.axis == "Y"]

        with col_x:
            st.markdown("#### Talousakseli (X) – 10 kysymystä")
            for item in x_qs:
                done_mark = "✅ " if item.id in st.session_state["v2_records"] else ""
                st.markdown(
                    f"**{done_mark}{item.id} · {item.subdimension}**  \n"
                    f"{item.statement}  \n"
                    f"<span style='color:#64748B; font-size:0.86rem;'>Jännite: {item.tradeoff_hint}</span>",
                    unsafe_allow_html=True,
                )
                st.divider()

        with col_y:
            st.markdown("#### Arvoakseli / GAL-TAN (Y) – 10 kysymystä")
            for item in y_qs:
                done_mark = "✅ " if item.id in st.session_state["v2_records"] else ""
                st.markdown(
                    f"**{done_mark}{item.id} · {item.subdimension}**  \n"
                    f"{item.statement}  \n"
                    f"<span style='color:#64748B; font-size:0.86rem;'>Jännite: {item.tradeoff_hint}</span>",
                    unsafe_allow_html=True,
                )
                st.divider()

    with tab_interview:
        # Kysymyksen valinta / eteneminen
        q_labels = [
            f"{'✅ ' if q.id in st.session_state['v2_records'] else ''}{q.id} ({q.axis}) – {q.subdimension}"
            for q in CORE_QUESTIONS_MALLI_A
        ]
        q_idx = st.selectbox(
            f"Valitse käsiteltävä kysymys ({role_mode.lower()}-tila):",
            options=list(range(len(CORE_QUESTIONS_MALLI_A))),
            index=st.session_state["v2_q_idx"],
            format_func=lambda i: q_labels[i],
        )
        st.session_state["v2_q_idx"] = q_idx
        q = CORE_QUESTIONS_MALLI_A[q_idx]
        existing: QuestionResponseRecord | None = st.session_state["v2_records"].get(q.id)

        st.markdown(f"### {q.id}: {q.statement}")
        st.caption(f"Akseli: **{'Talous (X)' if q.axis == 'X' else 'Arvot / GAL-TAN (Y)'}** · Jännite: *{q.tradeoff_hint}*")

        likert_val = st.radio(
            "Kantasi (pakotettu 1–6-asteikko, ei neutraalia keskikohtaa):",
            options=[1, 2, 3, 4, 5, 6],
            index=(existing.likert_answer - 1) if existing else 3,
            format_func=lambda v: LIKERT_6_LABELS[v],
            horizontal=True,
            key=f"likert_{q.id}",
        )
        init_expl = st.text_area(
            "Lyhyt perustelu (suositus 1–3 lausetta):",
            value=existing.initial_explanation if existing else "",
            height=90,
            key=f"init_{q.id}",
        )

        # Jatkokysymys 1: Aina täsmälleen sama vakioitu kysymys kaikille vastaajille
        fq1_std = generate_followup(q.id, 1, likert_val, init_expl, use_llm=False)
        st.success(f"**Jatkokysymys 1 (Vakioitu – sama kaikille):** {fq1_std.question_text}")
        f1_ans = st.text_area(
            "Vastauksesi 1. jatkokysymykseen (konkretia & priorisointi):",
            value=existing.followup_1_answer if existing else "",
            height=90,
            key=f"f1_ans_{q.id}",
        )

        # Jatkokysymys 2: Adaptiivinen (perustuu vastaajan valintaan, perusteluun ja 1. jatkovastaukseen)
        f2_q_key = f"f2_q_{q.id}"
        f2_src_key = f"f2_src_{q.id}"
        if existing and existing.followup_2_question and f2_q_key not in st.session_state:
            st.session_state[f2_q_key] = existing.followup_2_question
            st.session_state[f2_src_key] = "saved"

        if st.button("Generoi adaptiivinen jatkokysymys 2 (perustuu vastaukseesi)", key=f"btn_f2_{q.id}"):
            with st.spinner("Kielimalli muotoilee neutraalin adaptiivisen jatkokysymyksen vastauksesi pohjalta..."):
                fq2 = generate_followup(
                    q.id, 2, likert_val, init_expl,
                    followup_1_question=fq1_std.question_text,
                    followup_1_answer=f1_ans,
                    use_llm=use_llm,
                )
                st.session_state[f2_q_key] = fq2.question_text
                st.session_state[f2_src_key] = fq2.source

        f2_ans = ""
        if f2_q_key in st.session_state:
            src_label = (
                "live-kielimalli"
                if st.session_state.get(f2_src_key) == "llm"
                else "varakysymys (API-kiintiö / offline)"
                if st.session_state.get(f2_src_key) == "fallback"
                else "tallennettu"
            )
            st.info(f"**Jatkokysymys 2 (Adaptiivinen · {src_label}):** {st.session_state[f2_q_key]}")
            f2_ans = st.text_area(
                "Vastauksesi 2. jatkokysymykseen (vastanäkökulma & kipuraja):",
                value=existing.followup_2_answer if existing else "",
                height=90,
                key=f"f2_ans_{q.id}",
            )

        col_save, col_next = st.columns([1, 1])
        with col_save:
            if st.button("Tallenna vastaus", type="primary", key=f"save_{q.id}"):
                st.session_state["v2_records"][q.id] = QuestionResponseRecord(
                    question_id=q.id,
                    likert_answer=likert_val,
                    initial_explanation=init_expl,
                    followup_1_question=fq1_std.question_text,
                    followup_1_answer=f1_ans,
                    followup_2_question=st.session_state.get(f2_q_key, ""),
                    followup_2_answer=f2_ans,
                )
                st.success(f"Vastaus tallennettu kysymykseen {q.id}!")
        with col_next:
            if q_idx < len(CORE_QUESTIONS_MALLI_A) - 1 and st.button("Seuraava kysymys →", key=f"next_{q.id}"):
                st.session_state["v2_q_idx"] = q_idx + 1
                st.rerun()

        # Tulosnäkymä
        assessment: BlindCandidateAssessment | None = st.session_state.get("v2_assessment")
        if assessment is not None:
            st.divider()
            st.subheader("Sokean rubriikkipisteytyksen tulos")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Talous (X)", f"{assessment.x_total:+.2f}", f"Num {assessment.x_num:+.2f} / Teksti {assessment.x_qual:+.2f}")
            m2.metric("Arvot (Y)", f"{assessment.y_total:+.2f}", f"Num {assessment.y_num:+.2f} / Teksti {assessment.y_qual:+.2f}")
            m3.metric("Konkretiataso", f"{assessment.concreteness_score:.0f} / 100", f"Epävarmuus ±{assessment.uncertainty_radius:.2f}")
            m4.metric("Johdonmukaisuus", f"{assessment.consistency_score:.0f} / 100", f"Lähde: {assessment.scoring_source}")

            st.info(assessment.qualitative_summary)
            ref_df = load_2023_reference()
            fig = build_result_compass(assessment, ref_df)
            st.plotly_chart(fig, width="stretch")

            with st.expander("Kysymyskohtainen sokea rubriikkierittely ja sitaatit", expanded=True):
                for qs in assessment.question_scores:
                    st.markdown(
                        f"**{qs.question_id} ({qs.axis})** · Piste: `{qs.qualitative_score:+.2f}` · "
                        f"Konkretia: `{qs.concreteness:.0f}/100` · Johdonmukaisuus: `{qs.consistency_with_number:.0f}/100`  \n"
                        f"> *\"{qs.supporting_quote}\"*  \n"
                        f"{qs.rationale}"
                    )


if __name__ == "__main__":
    main()
