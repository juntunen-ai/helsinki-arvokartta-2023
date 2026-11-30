"""Vaihe 5: Interaktiivinen Helsingin vaalikoneen poliittinen nelikenttä (Streamlit + Plotly)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "helsinki_analyzed.parquet"

_coord_spec = importlib.util.spec_from_file_location("coordinates_mod", PROJECT_ROOT / "src" / "04_coordinates.py")
_coords = importlib.util.module_from_spec(_coord_spec)
assert _coord_spec is not None and _coord_spec.loader is not None
sys.modules[_coord_spec.name] = _coords
_coord_spec.loader.exec_module(_coords)

st.set_page_config(
    page_title="Helsingin vaalipiirin eduskuntavaalit 2023 – arvokartta",
    layout="wide",
    initial_sidebar_state="expanded",
)

LIKERT_LABELS = {
    1: "1 – Täysin eri mieltä",
    2: "2 – Jokseenkin eri mieltä",
    3: "3 – Ei samaa eikä eri mieltä",
    4: "4 – Jokseenkin samaa mieltä",
    5: "5 – Täysin samaa mieltä",
}

MAJOR_PARTIES_ORDER = ["KOK", "VIHR", "SDP", "VAS", "PS", "RKP", "KESK", "KD", "LIIK", "LIB"]


@st.cache_data(show_spinner=False)
def load_dataset(mtime: float = 0.0) -> pd.DataFrame:
    """Lataa analysoidun Parquet-aineiston levyltä (mtime päivittää välimuistin automaattisesti)."""
    _ = mtime
    if not PROCESSED_PATH.exists():
        raise FileNotFoundError(
            f"Analysoitua tiedostoa {PROCESSED_PATH} ei löytynyt. Aja ensin dataputki (01..04)."
        )
    return pd.read_parquet(PROCESSED_PATH)


def hex_to_rgba(hex_color: str, opacity: float = 0.16) -> str:
    """Muuntaa heksavärin (esim. #006288) Plotlylle sopivaksi rgba()-merkkijonoksi."""
    h = (hex_color or "#7F7F7F").lstrip("#")
    if len(h) != 6:
        return f"rgba(127, 127, 127, {opacity})"
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {opacity})"


def compute_confidence_ellipse(
    x: np.ndarray, y: np.ndarray, n_std: float = 1.25, num_points: int = 60
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Laskee 2D-luottamusellipsin koordinaatit puolueen ehdokasjoukolle."""
    if len(x) < 4:
        return None
    cov = np.cov(x, y)
    if np.any(np.isnan(cov)) or np.any(np.isinf(cov)):
        return None
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-4)
    theta = np.linspace(0.0, 2.0 * np.pi, num_points)
    ellipsis = (np.sqrt(vals[:, None]) * n_std) * np.vstack([np.cos(theta), np.sin(theta)])
    rotated = vecs @ ellipsis
    ex = np.clip(rotated[0, :] + np.mean(x), -1.0, 1.0)
    ey = np.clip(rotated[1, :] + np.mean(y), -1.0, 1.0)
    return ex, ey


def build_compass_figure(
    df: pd.DataFrame,
    show_ellipses: bool,
    show_shifts: bool,
    max_shift_arrows: int,
    selected_candidate_id: Optional[int],
) -> go.Figure:
    """Rakentaa interaktiivisen Plotly-nelikentän puolue-ellipseillä ja siirtymävektoreilla."""
    fig = go.Figure()

    # Taustan nelikenttäviivat ja kvadranttien selitteet
    # X: Vasemmisto (-1) ... Oikeisto (+1)
    # Y: Liberaali (-1, alhaalla) ... Konservatiivi (+1, ylhäällä)
    fig.add_hline(y=0.0, line_width=1.5, line_dash="solid", line_color="rgba(100,116,139,0.45)")
    fig.add_vline(x=0.0, line_width=1.5, line_dash="solid", line_color="rgba(100,116,139,0.45)")

    quadrant_annotations = [
        dict(x=-1.04, y=1.04, text="↖ Vasemmisto · Konservatiivi", xanchor="left", yanchor="top"),
        dict(x=1.04, y=1.04, text="Oikeisto · Konservatiivi ↗", xanchor="right", yanchor="top"),
        dict(x=-1.04, y=-1.04, text="↙ Vasemmisto · Liberaali", xanchor="left", yanchor="bottom"),
        dict(x=1.04, y=-1.04, text="Oikeisto · Liberaali ↘", xanchor="right", yanchor="bottom"),
    ]
    for q_ann in quadrant_annotations:
        fig.add_annotation(
            x=q_ann["x"],
            y=q_ann["y"],
            text=q_ann["text"],
            showarrow=False,
            font=dict(size=11, color="#475569"),
            bgcolor="rgba(248, 250, 252, 0.86)",
            borderpad=3,
            xanchor=q_ann["xanchor"],
            yanchor=q_ann["yanchor"],
        )

    # Järjestetään puolueet siten, että pääpuolueet piirtyvät selkeästi
    parties_present = list(df["party_short"].unique())
    parties_sorted = [p for p in MAJOR_PARTIES_ORDER if p in parties_present] + sorted(
        [p for p in parties_present if p not in MAJOR_PARTIES_ORDER]
    )

    # 1. Puolueiden painopisteet ja luottamusellipsit taustalle
    if show_ellipses:
        for party in parties_sorted:
            sub = df[df["party_short"] == party]
            if len(sub) < 4:
                continue
            p_color = str(sub["party_color"].iloc[0])
            x_vals = sub["plot_x"].to_numpy(dtype=float)
            y_vals = sub["plot_y"].to_numpy(dtype=float)
            ell = compute_confidence_ellipse(x_vals, y_vals, n_std=1.15)
            if ell is not None:
                ex, ey = ell
                fig.add_trace(
                    go.Scatter(
                        x=ex,
                        y=ey,
                        mode="lines",
                        fill="toself",
                        fillcolor=hex_to_rgba(p_color, 0.12),
                        line=dict(color=hex_to_rgba(p_color, 0.45), width=1.2, dash="dot"),
                        name=f"{party} alue",
                        legendgroup=party,
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
            # Puolueen keskipiste (painopiste)
            cx, cy = float(np.mean(x_vals)), float(np.mean(y_vals))
            fig.add_trace(
                go.Scatter(
                    x=[cx],
                    y=[cy],
                    mode="markers",
                    marker=dict(
                        size=15,
                        color=p_color,
                        symbol="diamond",
                        line=dict(width=2, color="#111827"),
                        opacity=0.95,
                    ),
                    name=f"{party} painopiste",
                    legendgroup=party,
                    showlegend=False,
                    hovertemplate=(
                        f"<b>{party} – Puolueen painopiste</b><br>"
                        f"Ehdokkaita: {len(sub)}<br>"
                        f"X (Talous): {cx:+.2f}<br>"
                        f"Y (Arvot): {cy:+.2f}<extra></extra>"
                    ),
                )
            )
            fig.add_annotation(
                x=cx,
                y=cy,
                text=f"<b>{party}</b>",
                showarrow=False,
                yshift=16,
                font=dict(size=10, color="#0F172A"),
                bgcolor="rgba(255, 255, 255, 0.88)",
                bordercolor=p_color,
                borderwidth=1.5,
                borderpad=2,
            )

    # 2. Ehdokaspisteet puolueittain
    for party in parties_sorted:
        sub = df[df["party_short"] == party]
        if sub.empty:
            continue
        p_color = str(sub["party_color"].iloc[0])
        symbols = np.where(sub["has_explanations"], "circle", "circle-open")
        sizes = np.where(sub["candidate_id"] == selected_candidate_id, 15, 9)
        line_widths = np.where(sub["candidate_id"] == selected_candidate_id, 2.8, 1.0)
        line_colors = np.where(sub["candidate_id"] == selected_candidate_id, "#111827", "#FFFFFF")

        customdata = np.stack(
            [
                sub["candidate_id"],
                sub["full_name"],
                sub["party_name"],
                sub["election_number"].fillna(0).astype(int),
                sub["x_num"],
                sub["plot_y_num"],
                sub["x_qual"],
                sub["plot_y_qual"],
                sub["shift_distance"],
                sub["rhetorical_style"],
                sub["missing_explanations_badge"],
            ],
            axis=-1,
        )

        fig.add_trace(
            go.Scatter(
                x=sub["plot_x"],
                y=sub["plot_y"],
                mode="markers",
                name=f"{party} ({len(sub)})",
                legendgroup=party,
                marker=dict(
                    size=sizes,
                    color=p_color,
                    symbol=symbols,
                    opacity=0.88,
                    line=dict(width=line_widths, color=line_colors),
                ),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[1]}</b> (nro %{customdata[3]})<br>"
                    "Puolue: %{customdata[2]}<br>"
                    "Koordinaatti: X=%{x:+.2f}, Y=%{y:+.2f}<br>"
                    "Numeerinen: (%{customdata[4]:+.2f}, %{customdata[5]:+.2f}) | "
                    "Laadullinen: (%{customdata[6]:+.2f}, %{customdata[7]:+.2f})<br>"
                    "Siirtymä ||Δ||: %{customdata[8]:.2f} · Tyyli: %{customdata[9]}<br>"
                    "<b>%{customdata[10]}</b><extra></extra>"
                ),
            )
        )

    # 3. Numeerinen -> Laadullinen siirtymävektorit (Shift View)
    if show_shifts:
        shift_candidates = df[df["has_explanations"]].sort_values("shift_distance", ascending=False)
        if selected_candidate_id is not None:
            sel_row = df[df["candidate_id"] == selected_candidate_id]
            shift_candidates = pd.concat([sel_row, shift_candidates]).drop_duplicates(subset=["candidate_id"])
        shift_candidates = shift_candidates.head(max_shift_arrows)

        for _, row in shift_candidates.iterrows():
            x0, y0 = float(row["x_num"]), float(row["plot_y_num"])
            x1, y1 = float(row["x_qual"]), float(row["plot_y_qual"])
            if np.hypot(x1 - x0, y1 - y0) < 0.02:
                continue
            is_sel = int(row["candidate_id"]) == selected_candidate_id
            fig.add_annotation(
                x=x1,
                y=y1,
                ax=x0,
                ay=y0,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                text="",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.1,
                arrowwidth=2.4 if is_sel else 1.5,
                arrowcolor="#111827" if is_sel else "rgba(30, 41, 59, 0.65)",
            )

    # Korostetaan valittu ehdokas renkaalla
    if selected_candidate_id is not None:
        sel = df[df["candidate_id"] == selected_candidate_id]
        if not sel.empty:
            r = sel.iloc[0]
            sel_x = float(r["plot_x"])
            sel_y = float(r["plot_y"])
            ax_offset = -75 if sel_x > 0.62 else (75 if sel_x < -0.62 else 0)
            fig.add_annotation(
                x=sel_x,
                y=sel_y,
                text=f"<b>{r['full_name']} ({r['party_short']})</b>",
                showarrow=True,
                arrowhead=2,
                ax=ax_offset,
                ay=34 if sel_y > 0.72 else -34,
                bgcolor="rgba(17, 24, 39, 0.90)",
                font=dict(color="#FFFFFF", size=12),
                bordercolor=str(r["party_color"]),
                borderwidth=2,
                borderpad=4,
            )

    y_axis_title = "◄ Liberaali / GAL (-1)   ·   ARVOT (Y)   ·   Konservatiivi / TAN (+1) ►"

    fig.update_layout(
        height=700,
        margin=dict(l=64, r=24, t=20, b=130),
        plot_bgcolor="#F8FAFC",
        paper_bgcolor="#FFFFFF",
        xaxis=dict(
            title=dict(
                text="◄ Vasemmisto (-1)   ·   TALOUS (X)   ·   Oikeisto (+1) ►",
                font=dict(size=12, color="#0F172A"),
                standoff=10,
            ),
            range=[-1.08, 1.08],
            dtick=0.5,
            gridcolor="rgba(203, 213, 225, 0.55)",
            zeroline=False,
            constrain="domain",
        ),
        yaxis=dict(
            title=dict(
                text=y_axis_title,
                font=dict(size=12, color="#0F172A"),
                standoff=10,
            ),
            range=[-1.08, 1.08],
            dtick=0.5,
            gridcolor="rgba(203, 213, 225, 0.55)",
            zeroline=False,
            scaleanchor="x",
            scaleratio=1.0,
            constrain="domain",
        ),
        legend=dict(
            title=dict(text="Puolueet: ", font=dict(size=12, color="#334155")),
            orientation="h",
            yanchor="top",
            y=-0.16,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="rgba(203,213,225,0.7)",
            borderwidth=1,
            itemsizing="constant",
        ),
        clickmode="event+select",
    )
    return fig


def render_inspector_panel(
    row: pd.Series,
    coord_mode: str,
    alpha: float,
) -> None:
    """Piirtää valitun ehdokkaan tarkastelukortin (Inspector Panel) täysleveänä kahdessa sarakkeessa."""
    party_color = str(row.get("party_color", "#006288"))
    has_expl = bool(row.get("has_explanations", False))

    col_profile, col_quotes = st.columns([1.0, 1.15], gap="large")

    with col_profile:
        st.markdown(
            f"""
            <div style="border-left: 6px solid {party_color}; padding: 12px 16px; background: #F8FAFC; border-radius: 6px; margin-bottom: 12px;">
                <div style="font-size: 0.85rem; font-weight: 700; color: {party_color}; text-transform: uppercase;">
                    {row['party_name']} ({row['party_short']}) · Äänestysnumero {int(row['election_number']) if pd.notna(row['election_number']) else '-'}
                </div>
                <h3 style="margin: 4px 0 6px 0; color: #0F172A;">{row['full_name']}</h3>
                <div style="font-size: 0.88rem; color: #475569;">
                    Ikä: <b>{int(row['age']) if pd.notna(row['age']) else '–'}</b> ·
                    Ammatti: <b>{row.get('occupation') or '–'}</b> ·
                    Koulutus: <b>{row.get('education') or '–'}</b><br>
                    Poliittinen tausta: <b>{row.get('political_experience') or '–'}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not has_expl:
            st.warning("⚠️ **Ei sanallisia perusteluita** — Ehdokas on vastannut vain numeroilla (`X_total = X_num`).")

        if coord_mode.startswith("Pelkkä numeerinen"):
            active_label = "Valittu · Num."
        elif coord_mode.startswith("Pelkkä laadullinen"):
            active_label = "Valittu · Laad."
        else:
            active_label = f"Hybridi (α={alpha:.2f})"

        shift_badge = (
            f"<span style='color:#047857; font-size:0.78rem; font-weight:600;'>Δ = {row['shift_distance']:.2f}</span>"
            if has_expl
            else "<span style='color:#64748B; font-size:0.78rem;'>Ei tekstiä</span>"
        )

        st.markdown(
            f"""
            <div style="display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; margin-bottom: 14px;">
                <div style="background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 10px 12px;">
                    <div style="font-size: 0.76rem; color: #64748B; font-weight: 600; margin-bottom: 4px;">Numeerinen</div>
                    <div style="font-size: 0.95rem; font-weight: 700; color: #0F172A; line-height: 1.35;">
                        X: {row['x_num']:+.2f}<br>Y: {row['y_num']:+.2f}
                    </div>
                </div>
                <div style="background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 10px 12px;">
                    <div style="font-size: 0.76rem; color: #64748B; font-weight: 600; margin-bottom: 4px;">Laadullinen</div>
                    <div style="font-size: 0.95rem; font-weight: 700; color: #0F172A; line-height: 1.35;">
                        X: {row['x_qual']:+.2f}<br>Y: {row['y_qual']:+.2f}
                    </div>
                    <div style="margin-top: 2px;">{shift_badge}</div>
                </div>
                <div style="background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 8px; padding: 10px 12px;">
                    <div style="font-size: 0.76rem; color: #1D4ED8; font-weight: 600; margin-bottom: 4px;">{active_label}</div>
                    <div style="font-size: 0.95rem; font-weight: 700; color: #0F172A; line-height: 1.35;">
                        X: {row['plot_x']:+.2f}<br>Y: {row['plot_y']:+.2f}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### 🧠 Laadullinen profiili ja retoriikka")
        st.info(str(row.get("qualitative_summary") or "Ei tiivistelmää."))

        st.markdown(f"**Retorinen tyyli:** `{row.get('rhetorical_style', '–')}`")
        st.markdown(f"**Ristiriidat / vivahteet:** {row.get('contradictions_or_nuances', '–')}")

        try:
            themes = json.loads(row.get("helsinki_focus_themes", "[]"))
        except Exception:
            themes = []
        if themes:
            badges_html = " ".join(
                f"<span style='background:#E2E8F0; color:#1E293B; padding:4px 10px; border-radius:999px; font-size:0.8rem; margin-right:6px; display:inline-block; margin-bottom:4px;'>#{t}</span>"
                for t in themes
            )
            st.markdown(f"**Keskeiset Helsinki-teemat:**<br>{badges_html}", unsafe_allow_html=True)

        try:
            promises = json.loads(row.get("election_promises", "[]"))
        except Exception:
            promises = []
        if promises:
            with st.expander("📌 Vaalilupaukset ja Helsinki-linjaus", expanded=False):
                for idx, p in enumerate(promises, start=1):
                    st.markdown(f"**{idx}.** {p}")
                if row.get("municipality_pitch"):
                    st.markdown("---")
                    st.markdown(f"**Miten kehittäisi Helsinkiä:** *{row['municipality_pitch']}*")

    with col_quotes:
        st.markdown("#### 💬 Suorat lainaukset avoimista perusteluista teemoittain")
        try:
            expl_list: List[Dict[str, Any]] = json.loads(row.get("explanations_by_theme", "[]"))
        except Exception:
            expl_list = []

        if not expl_list:
            st.caption("Ehdokas ei ole kirjoittanut avoimia perusteluita vaalikonekysymyksiin.")
        else:
            by_cat: Dict[str, List[Dict[str, Any]]] = {}
            for item in expl_list:
                cat = item.get("category") or "Yleinen"
                by_cat.setdefault(cat, []).append(item)

            for cat_idx, (cat_name, items) in enumerate(by_cat.items()):
                with st.expander(f"📂 {cat_name} ({len(items)} perustelua)", expanded=(cat_idx == 0)):
                    for q_item in items:
                        ans_val = q_item.get("answer")
                        ans_label = LIKERT_LABELS.get(ans_val, f"Vastaus: {ans_val}")
                        st.markdown(
                            f"**Q{q_item.get('question_id')}: {q_item.get('question_text')}**  \n"
                            f"<span style='color:#2563EB; font-size:0.85rem; font-weight:600;'>{ans_label}</span>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(f"> *\"{q_item.get('explanation')}\"*")


def main() -> None:
    st.markdown(
        """
        <style>
        [data-testid="stMainBlockContainer"] {
            max-width: 100% !important;
            padding-top: 1.75rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            padding-bottom: 2.5rem !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.35rem !important;
            overflow: visible !important;
            text-overflow: clip !important;
        }
        [data-testid="stMetricLabel"] p {
            font-size: 0.85rem !important;
            white-space: normal !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "<h1 style='margin: 0 0 0.2rem 0; font-size: 1.55rem; line-height: 1.25; font-weight: 700; color: #0F172A;'>"
        "Helsingin vaalipiirin eduskuntavaalit 2023 – vaalikoneanalyysi ja poliittinen nelikenttä"
        "</h1>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Ylen vuoden 2023 eduskuntavaalikoneen (Helsingin vaalipiiri) kvantitatiivisten Likert-vastausten ja avoimien perusteluiden laadullisen analyysin yhdistävä arvokartta."
    )

    df_raw = load_dataset(PROCESSED_PATH.stat().st_mtime if PROCESSED_PATH.exists() else 0.0)

    # Sivupalkin suodattimet ja asetukset
    with st.sidebar:
        st.header("⚙️ Nelikentän asetukset")

        coord_mode = st.radio(
            "Näytettävä koordinaatti:",
            options=[
                "Yhdistetty (Hybrid Score)",
                "Pelkkä numeerinen (X_num, Y_num)",
                "Pelkkä laadullinen (X_qual, Y_qual)",
            ],
            index=0,
        )

        alpha = st.slider(
            "Numeerisen datan painokerroin (α):",
            min_value=0.0,
            max_value=1.0,
            value=0.6,
            step=0.05,
            disabled=(coord_mode != "Yhdistetty (Hybrid Score)"),
            help="X_total = α * X_num + (1 - α) * X_qual. Oletus α = 0.6.",
        )

        show_ellipses = st.checkbox("Näytä puolueiden painopisteet ja luottamusellipsit", value=True)
        show_shifts = st.checkbox(
            "Näytä siirtymävektorit (Numeerinen → Laadullinen)",
            value=True,
            help="Piirtää nuolen ehdokkaan numerovastauksesta (X_num, Y_num) sanallisten perusteluiden pisteeseen (X_qual, Y_qual).",
        )
        max_shift_arrows = st.slider(
            "Siirtymänuolten enimmäismäärä:",
            min_value=5,
            max_value=120,
            value=35,
            step=5,
            disabled=not show_shifts,
        )

        st.divider()
        st.subheader("🔍 Suodata ehdokkaita")
        all_parties = list(df_raw["party_short"].unique())
        ordered_parties = [p for p in MAJOR_PARTIES_ORDER if p in all_parties] + sorted(
            [p for p in all_parties if p not in MAJOR_PARTIES_ORDER]
        )
        default_parties = [p for p in MAJOR_PARTIES_ORDER if p in ordered_parties] or ordered_parties

        selected_parties = st.multiselect(
            "Puolueet:",
            options=ordered_parties,
            default=default_parties,
        )

        only_with_text = st.checkbox("Vain sanallisia perusteluita kirjoittaneet", value=False)
        only_incumbents = st.checkbox("Vain nykyiset valtuutetut / edustajat", value=False)
        name_query = st.text_input("Hae ehdokkaan nimellä tai teemalla:", value="").strip()

    # Suodatus ja dynaaminen koordinaattien laskenta
    df = df_raw.copy()
    if selected_parties:
        df = df[df["party_short"].isin(selected_parties)]
    if only_with_text:
        df = df[df["has_explanations"]]
    if only_incumbents:
        df = df[df["is_incumbent"]]
    if name_query:
        q_low = name_query.lower()
        mask = (
            df["full_name"].str.lower().str.contains(q_low, na=False)
            | df["qualitative_summary"].str.lower().str.contains(q_low, na=False)
            | df["helsinki_focus_themes"].str.lower().str.contains(q_low, na=False)
        )
        df = df[mask]

    if df.empty:
        st.warning("Valituilla suodattimilla ei löytynyt yhtään ehdokasta. Muuta suodattimia sivupalkista.")
        return

    # Lasketaan näytettävät koordinaatit valitun tilan mukaan
    # X: Vasemmisto (-1) ... Oikeisto (+1), Y: Liberaali (-1, alhaalla) ... Konservatiivi (+1, ylhäällä)
    eff_alpha = 1.0 if coord_mode.startswith("Pelkkä numeerinen") else (0.0 if coord_mode.startswith("Pelkkä laadullinen") else alpha)

    x_tots = np.where(
        df["has_explanations"],
        np.clip(eff_alpha * df["x_num"] + (1.0 - eff_alpha) * df["x_qual"], -1.0, 1.0),
        df["x_num"],
    )
    y_tots = np.where(
        df["has_explanations"],
        np.clip(eff_alpha * df["y_num"] + (1.0 - eff_alpha) * df["y_qual"], -1.0, 1.0),
        df["y_num"],
    )

    df["plot_x"] = x_tots
    df["plot_y"] = y_tots
    df["plot_y_num"] = df["y_num"]
    df["plot_y_qual"] = df["y_qual"]

    # Yläpalkin yhteenvetomittarit
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Suodatettuja ehdokkaita", f"{len(df)} / {len(df_raw)}")
    m2.metric(
        "Perusteluita antaneet",
        f"{int(df['has_explanations'].sum())} ({df['has_explanations'].mean()*100:.1f} %)",
    )
    expl_df = df[df["has_explanations"]]
    mean_shift = expl_df["shift_distance"].mean() if not expl_df.empty else np.nan
    m3.metric("Keskisiirtymä ||Δ||", f"{mean_shift:.2f}" if pd.notna(mean_shift) else "–")
    top_shifter = df.sort_values("shift_distance", ascending=False).iloc[0]
    m4.metric(
        "Suurin siirtymä (num. vs. laad.)",
        f"{top_shifter['full_name']} ({top_shifter['party_short']})",
        f"||Δ|| = {top_shifter['shift_distance']:.2f}",
    )

    # Ehdokasvalinnan tilanhallinta
    candidate_options = df.sort_values(["party_short", "last_name", "first_name"])[
        ["candidate_id", "full_name", "party_short", "election_number", "missing_explanations_badge"]
    ].to_dict("records")
    id_to_label = {
        int(r["candidate_id"]): (
            f"{r['full_name']} ({r['party_short']}, nro {int(r['election_number']) if pd.notna(r['election_number']) else '-'})"
            f" {r['missing_explanations_badge']}".strip()
        )
        for r in candidate_options
    }
    available_ids = list(id_to_label.keys())

    if "selected_cid" not in st.session_state or st.session_state["selected_cid"] not in available_ids:
        # Oletuksena valitaan ehdokas, jolla on runsaasti perusteluita
        with_expl = df[df["has_explanations"]].sort_values("explanation_count", ascending=False)
        st.session_state["selected_cid"] = int(with_expl.iloc[0]["candidate_id"]) if not with_expl.empty else available_ids[0]

    # 1. Nelikenttäkuvaaja täysleveänä
    fig = build_compass_figure(
        df=df,
        show_ellipses=show_ellipses,
        show_shifts=show_shifts,
        max_shift_arrows=max_shift_arrows,
        selected_candidate_id=st.session_state["selected_cid"],
    )
    event = st.plotly_chart(
        fig,
        width="stretch",
        key="compass_plot",
        on_select="rerun",
        selection_mode="points",
    )
    # Jos käyttäjä klikkaa pistettä kuvaajassa, päivitetään ehdokaskortti
    if event and hasattr(event, "selection") and event.selection and event.selection.get("points"):
        pts = event.selection["points"]
        for pt in pts:
            cdata = pt.get("customdata")
            if cdata and len(cdata) > 0:
                clicked_id = int(cdata[0])
                if clicked_id in available_ids and clicked_id != st.session_state["selected_cid"]:
                    st.session_state["selected_cid"] = clicked_id
                    st.rerun()

    with st.expander("📊 Puolueiden keskiarvot ja numeroiden vs. tekstien erot", expanded=False):
        st.caption(
            "Asteikko: Talous -1 (vasemmisto) … +1 (oikeisto) · "
            "Arvot -1 (liberaali) … +1 (konservatiivi) · "
            "Keskisiirtymä kuvaa numerovastausten ja sanallisten perusteluiden keskimääräistä eroa."
        )
        st.markdown(
            """
            <div style="background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 10px 14px; font-size: 0.86rem; color: #334155; margin-bottom: 10px; line-height: 1.5;">
                <b>Miten lukuja luetaan (esim. Talous +0.45):</b>
                Asteikko kulkee välillä <code>-1.00</code> … <code>+1.00</code>, jossa <code>0.00</code> on keskikohta.
                Esimerkiksi <b>+0.45</b> tarkoittaa selkeää mutta ei äärimmäistä talousoikeistoa (noin puolivälissä keskustan ja äärimmäisen oikeiston välillä; vaalikoneen 1–5-asteikolla <code>+0.50</code> vastaa keskimäärin vastausta <i>"jokseenkin samaa mieltä"</i> oikeistolaisten talousväittämien kanssa).
                Arvoakselilla miinusluku (esim. <code>-0.45</code>) kuvaa liberaalia ja plusluku (esim. <code>+0.45</code>) konservatiivista linjaa.<br>
                <b>Mitä kartan nuolet tarkoittavat:</b>
                Nuolen alkupää on ehdokkaan sijainti pelkkien 1–5-numerovastausten perusteella ja nuolen kärki paikka, johon avoimet sanalliset perustelut hänet vievät.
                Pitkä nuoli kertoo, että tekstiperustelut painottavat eri suuntaan tai eri voimakkuudella kuin pelkät numerovalinnat; lyhyt nuoli tarkoittaa, että numerot ja tekstit ovat hyvin linjassa keskenään.
            </div>
            """,
            unsafe_allow_html=True,
        )
        party_summary = (
            df.groupby(["party_short", "party_name"], as_index=False)
            .agg(
                Ehdokkaita=("candidate_id", "count"),
                Perusteluita_pct=("has_explanations", lambda s: round(100.0 * s.mean(), 1)),
                X_num=("x_num", lambda s: round(s.mean(), 2)),
                X_qual=("x_qual", lambda s: round(s.mean(), 2)),
                X_hybrid=("plot_x", lambda s: round(s.mean(), 2)),
                Y_num=("plot_y_num", lambda s: round(s.mean(), 2)),
                Y_qual=("plot_y_qual", lambda s: round(s.mean(), 2)),
                Y_hybrid=("plot_y", lambda s: round(s.mean(), 2)),
                Keskisiirtyma=("shift_distance", lambda s: round(s.mean(), 2)),
            )
            .sort_values("X_hybrid", ascending=True)
        )
        st.dataframe(
            party_summary,
            width="stretch",
            hide_index=True,
            column_config={
                "party_short": st.column_config.TextColumn("Lyhenne", help="Puolueen lyhenne"),
                "party_name": st.column_config.TextColumn("Puolue", help="Puolueen koko nimi"),
                "Ehdokkaita": st.column_config.NumberColumn("Ehdokkaita", format="%d", help="Suodatettujen ehdokkaiden lukumäärä"),
                "Perusteluita_pct": st.column_config.NumberColumn(
                    "Perusteluita (%)",
                    format="%.1f %%",
                    help="Osuus ehdokkaista, jotka ovat kirjoittaneet sanallisia perusteluita",
                ),
                "X_num": st.column_config.NumberColumn(
                    "Talous (numerot)",
                    format="%.2f",
                    help="Pelkkien 1–5-numerovastausten talouslinja (-1 vasemmisto, +1 oikeisto)",
                ),
                "X_qual": st.column_config.NumberColumn(
                    "Talous (tekstit)",
                    format="%.2f",
                    help="Sanallisista perusteluista arvioitu talouslinja (-1 vasemmisto, +1 oikeisto)",
                ),
                "X_hybrid": st.column_config.NumberColumn(
                    "Talous (kartalla)",
                    format="%.2f",
                    help="Kartalla käytetty yhdistetty talouskoordinaatti (-1 vasemmisto, +1 oikeisto)",
                ),
                "Y_num": st.column_config.NumberColumn(
                    "Arvot (numerot)",
                    format="%.2f",
                    help="Pelkkien 1–5-numerovastausten arvolinja (-1 liberaali, +1 konservatiivi)",
                ),
                "Y_qual": st.column_config.NumberColumn(
                    "Arvot (tekstit)",
                    format="%.2f",
                    help="Sanallisista perusteluista arvioitu arvolinja (-1 liberaali, +1 konservatiivi)",
                ),
                "Y_hybrid": st.column_config.NumberColumn(
                    "Arvot (kartalla)",
                    format="%.2f",
                    help="Kartalla käytetty yhdistetty arvokoordinaatti (-1 liberaali, +1 konservatiivi)",
                ),
                "Keskisiirtyma": st.column_config.NumberColumn(
                    "Keskisiirtymä",
                    format="%.2f",
                    help="Keskimääräinen etäisyys numerovastausten ja sanallisten perusteluiden välillä",
                ),
            },
        )

    # 2. Ehdokaspaneeli nelikentän alla
    st.divider()
    st.subheader("🪪 Ehdokaskortti")
    selected_cid = st.selectbox(
        "Valitse ehdokas listasta tai klikkaa pistettä nelikentässä:",
        options=available_ids,
        index=available_ids.index(st.session_state["selected_cid"]),
        format_func=lambda cid: id_to_label.get(cid, str(cid)),
    )
    if selected_cid != st.session_state["selected_cid"]:
        st.session_state["selected_cid"] = selected_cid
        st.rerun()

    sel_row = df[df["candidate_id"] == st.session_state["selected_cid"]].iloc[0]
    render_inspector_panel(
        sel_row,
        coord_mode=coord_mode,
        alpha=alpha,
    )


if __name__ == "__main__":
    main()
