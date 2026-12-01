const YEARS = [2015, 2019, 2023];

const hState = {
  data: null,
  scope: "finland", // "finland" | "helsinki"
  focusParty: "KOK", // party code or "NONE"
  maxYear: 2023,
  selectedParties: new Set(["KOK", "VIHR", "SDP", "VAS", "PS", "RKP", "KESK", "KD", "LIIK", "LIB"]),
  animTimer: null,
};

let initialized = false;
let els = null;

function fmtSigned(val, decimals = 2) {
  if (val == null || Number.isNaN(val)) return "–";
  const n = Number(val);
  const absFixed = Math.abs(n).toFixed(decimals);
  if (Number(absFixed) === 0) return (n < 0 ? "" : "+") + absFixed;
  return (n >= 0 ? "+" : "-") + absFixed;
}

function getElements() {
  return {
    scopeRadios: document.querySelectorAll('input[name="hist-scope"]'),
    focusSelect: document.getElementById("hist-focus-party"),
    yearSlider: document.getElementById("hist-year-slider"),
    yearOutput: document.getElementById("hist-year-output"),
    playBtn: document.getElementById("hist-play-btn"),
    partyPills: document.getElementById("hist-party-pills"),
    kpiValueShift: document.getElementById("hist-kpi-y-shift"),
    kpiValueDesc: document.getElementById("hist-kpi-y-desc"),
    kpiEconShift: document.getElementById("hist-kpi-x-shift"),
    kpiEconDesc: document.getElementById("hist-kpi-x-desc"),
    kpiConsShare: document.getElementById("hist-kpi-cons-share"),
    kpiConsDesc: document.getElementById("hist-kpi-cons-desc"),
    kpiRegional: document.getElementById("hist-kpi-regional"),
    kpiRegionalDesc: document.getElementById("hist-kpi-regional-desc"),
    trajPlot: document.getElementById("hist-trajectory-plot"),
    econPlot: document.getElementById("hist-econ-plot"),
    valPlot: document.getElementById("hist-val-plot"),
    distHeading: document.getElementById("hist-dist-heading"),
    distPlot: document.getElementById("hist-dist-plot"),
    anchorHeading: document.getElementById("hist-anchor-heading"),
    anchorPlot: document.getElementById("hist-anchor-plot"),
    tableBody: document.getElementById("hist-summary-tbody"),
    methodologyText: document.getElementById("hist-methodology-text"),
  };
}

function getVisiblePoints(partyObj) {
  return (partyObj?.points || []).filter((p) => p.year <= hState.maxYear);
}

function renderPartyPills() {
  const scopeData = hState.data.scopes[hState.scope];
  const tracked = hState.data.meta.tracked_parties;
  els.partyPills.replaceChildren();

  for (const code of tracked) {
    const pObj = scopeData.parties[code];
    if (!pObj) continue;
    const btn = document.createElement("button");
    btn.type = "button";
    const active = hState.selectedParties.has(code);
    btn.className = "party-pill" + (active ? " active" : "");
    btn.setAttribute("aria-pressed", String(active));

    const dot = document.createElement("span");
    dot.className = "party-pill-dot";
    dot.style.backgroundColor = pObj.color;

    const lbl = document.createElement("span");
    lbl.textContent = code;

    btn.append(dot, lbl);
    btn.addEventListener("click", () => {
      if (hState.selectedParties.has(code)) {
        if (hState.selectedParties.size > 1) hState.selectedParties.delete(code);
      } else {
        hState.selectedParties.add(code);
      }
      renderPartyPills();
      renderHistoryViews();
    });
    els.partyPills.append(btn);
  }
}

function renderFocusSelect() {
  const scopeData = hState.data.scopes[hState.scope];
  const tracked = hState.data.meta.tracked_parties;
  els.focusSelect.replaceChildren();

  const noneOpt = document.createElement("option");
  noneOpt.value = "NONE";
  noneOpt.textContent = "Kaikki puolueet tasavahvasti";
  if (hState.focusParty === "NONE") noneOpt.selected = true;
  els.focusSelect.append(noneOpt);

  for (const code of tracked) {
    const pObj = scopeData.parties[code];
    if (!pObj) continue;
    const opt = document.createElement("option");
    opt.value = code;
    opt.textContent = `${code} – ${pObj.name}`;
    if (hState.focusParty === code) opt.selected = true;
    els.focusSelect.append(opt);
  }
}

function renderKpis() {
  const scopeData = hState.data.scopes[hState.scope];
  const focusCode = hState.focusParty !== "NONE" && scopeData.parties[hState.focusParty] ? hState.focusParty : "KOK";
  const pObj = scopeData.parties[focusCode];
  if (!pObj || !pObj.points.length) return;

  const pts = pObj.points;
  const first = pts[0];
  const last = pts[pts.length - 1];
  const dY = last.y_z - first.y_z;
  const dX = last.x_z - first.x_z;

  const yDir =
    Math.abs(dY) < 0.04
      ? "lähes ennallaan"
      : dY > 0
      ? "konservatiivisempaan suuntaan"
      : "liberaalimpaan suuntaan";
  const xDir =
    Math.abs(dX) < 0.04
      ? "lähes ennallaan"
      : dX > 0
      ? "oikeammalle taloudessa"
      : "vasemmammalle taloudessa";

  els.kpiValueShift.textContent = `${pObj.party}: ${fmtSigned(dY)} σ`;
  els.kpiValueDesc.textContent = `${first.year} (${fmtSigned(first.y_z)}) → ${last.year} (${fmtSigned(last.y_z)}), ${yDir}`;

  els.kpiEconShift.textContent = `${pObj.party}: ${fmtSigned(dX)} σ`;
  els.kpiEconDesc.textContent = `${first.year} (${fmtSigned(first.x_z)}) → ${last.year} (${fmtSigned(last.x_z)}), ${xDir}`;

  els.kpiConsShare.textContent = `${first.cons_pct.toFixed(1)} % → ${last.cons_pct.toFixed(1)} %`;
  els.kpiConsDesc.textContent = `Osuus ${pObj.party}-ehdokkaista arvoakselin konservatiivipuolella (Y > 0)`;

  const finP = hState.data.scopes.finland.parties[focusCode]?.points.find((p) => p.year === 2023);
  const hkiP = hState.data.scopes.helsinki.parties[focusCode]?.points.find((p) => p.year === 2023);
  if (finP && hkiP) {
    els.kpiRegional.textContent = `HKI ${fmtSigned(hkiP.y_z)} vs. Suomi ${fmtSigned(finP.y_z)}`;
    const gap = finP.y_z - hkiP.y_z;
    els.kpiRegionalDesc.textContent =
      `2023 arvoero: Helsinki ${gap > 0 ? "liberaalimpi" : "konservatiivisempi"} (${Math.abs(gap).toFixed(2)} σ)`;
  } else {
    els.kpiRegional.textContent = "–";
    els.kpiRegionalDesc.textContent = "";
  }
}

function renderTrajectoryPlot() {
  const scopeData = hState.data.scopes[hState.scope];
  const hasFocus = hState.focusParty !== "NONE";
  const traces = [];
  const annotations = [
    {
      x: -1.82,
      y: 1.82,
      text: "↖ Vasemmisto · Konservatiivi",
      showarrow: false,
      font: { size: 11, color: "#475569" },
      bgcolor: "rgba(248,250,252,0.88)",
      borderpad: 3,
      xanchor: "left",
      yanchor: "top",
    },
    {
      x: 1.82,
      y: 1.82,
      text: "Oikeisto · Konservatiivi ↗",
      showarrow: false,
      font: { size: 11, color: "#475569" },
      bgcolor: "rgba(248,250,252,0.88)",
      borderpad: 3,
      xanchor: "right",
      yanchor: "top",
    },
    {
      x: -1.82,
      y: -1.82,
      text: "↙ Vasemmisto · Liberaali",
      showarrow: false,
      font: { size: 11, color: "#475569" },
      bgcolor: "rgba(248,250,252,0.88)",
      borderpad: 3,
      xanchor: "left",
      yanchor: "bottom",
    },
    {
      x: 1.82,
      y: -1.82,
      text: "Oikeisto · Liberaali ↘",
      showarrow: false,
      font: { size: 11, color: "#475569" },
      bgcolor: "rgba(248,250,252,0.88)",
      borderpad: 3,
      xanchor: "right",
      yanchor: "bottom",
    },
  ];

  const tracked = hState.data.meta.tracked_parties;
  // Draw dimmed parties first, focused party on top
  const orderedDraw = [...tracked].sort((a, b) => {
    if (a === hState.focusParty) return 1;
    if (b === hState.focusParty) return -1;
    return 0;
  });

  for (const code of orderedDraw) {
    if (!hState.selectedParties.has(code)) continue;
    const pObj = scopeData.parties[code];
    if (!pObj) continue;
    const pts = getVisiblePoints(pObj);
    if (!pts.length) continue;

    const isFocus = !hasFocus || code === hState.focusParty;
    const opacity = isFocus ? 1.0 : 0.24;
    const lineWidth = hasFocus && code === hState.focusParty ? 4.0 : 2.2;

    const sizes = pts.map((p, idx) => {
      if (idx === pts.length - 1) return isFocus ? 15 : 11;
      return idx === 0 ? 7 : 10;
    });
    const symbols = pts.map((p, idx) => {
      if (idx === pts.length - 1) return "diamond";
      return idx === 0 ? "circle-open" : "circle";
    });

    traces.push({
      type: "scatter",
      mode: "lines+markers",
      name: `${code} (${pts[0].year}–${pts[pts.length - 1].year})`,
      x: pts.map((p) => p.x_z),
      y: pts.map((p) => p.y_z),
      opacity,
      line: { color: pObj.color, width: lineWidth },
      marker: {
        size: sizes,
        color: pObj.color,
        symbol: symbols,
        line: { width: isFocus ? 2 : 1, color: "#0F172A" },
      },
      customdata: pts.map((p) => [code, pObj.name, p.year, p.n, p.cons_pct.toFixed(1), p.y_std.toFixed(2)]),
      hovertemplate:
        "<b>%{customdata[1]} (%{customdata[0]}) · %{customdata[2]}</b><br>" +
        "Ehdokkaita: %{customdata[3]}<br>" +
        "Talous (X): %{x:+.2f} σ · Arvot (Y): %{y:+.2f} σ<br>" +
        "Konservatiivipuolella (Y > 0): %{customdata[4]} % · Hajonta: %{customdata[5]} σ<extra></extra>",
    });

    // Directional arrows between consecutive election years
    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i];
      const b = pts[i + 1];
      if (Math.hypot(b.x_z - a.x_z, b.y_z - a.y_z) < 0.05) continue;
      annotations.push({
        x: b.x_z,
        y: b.y_z,
        ax: a.x_z,
        ay: a.y_z,
        xref: "x",
        yref: "y",
        axref: "x",
        ayref: "y",
        text: "",
        showarrow: true,
        arrowhead: 2,
        arrowsize: 1.0,
        arrowwidth: isFocus ? 2.4 : 1.1,
        arrowcolor: isFocus ? pObj.color : "rgba(100,116,139,0.28)",
      });
    }

    // Label at latest point (+ year tags for focused party)
    const last = pts[pts.length - 1];
    annotations.push({
      x: last.x_z,
      y: last.y_z,
      text: `<b>${code} ${last.year}</b>`,
      showarrow: false,
      yshift: last.y_z > 1.35 ? -18 : 17,
      font: { size: isFocus ? 11 : 9, color: isFocus ? "#0F172A" : "#64748B" },
      bgcolor: isFocus ? "rgba(255,255,255,0.92)" : "rgba(255,255,255,0.65)",
      bordercolor: isFocus ? pObj.color : "rgba(203,213,225,0.5)",
      borderwidth: isFocus ? 1.8 : 1,
      borderpad: 2,
    });

    if (hasFocus && code === hState.focusParty && pts.length > 1) {
      for (let i = 0; i < pts.length - 1; i++) {
        annotations.push({
          x: pts[i].x_z,
          y: pts[i].y_z,
          text: `${pts[i].year}`,
          showarrow: false,
          yshift: -15,
          font: { size: 10, color: "#334155" },
          bgcolor: "rgba(255,255,255,0.85)",
          borderpad: 1,
        });
      }
    }
  }

  const layout = {
    height: 620,
    margin: { l: 64, r: 24, t: 20, b: 118 },
    plot_bgcolor: "#F8FAFC",
    paper_bgcolor: "#FFFFFF",
    shapes: [
      { type: "line", x0: -1.88, x1: 1.88, y0: 0, y1: 0, line: { width: 1.5, color: "rgba(100,116,139,0.45)" } },
      { type: "line", x0: 0, x1: 0, y0: -1.88, y1: 1.88, line: { width: 1.5, color: "rgba(100,116,139,0.45)" } },
    ],
    annotations,
    xaxis: {
      title: { text: "◄ Vasemmisto   ·   TALOUS (X, Z-piste)   ·   Oikeisto ►", font: { size: 12, color: "#0F172A" }, standoff: 10 },
      range: [-1.88, 1.88],
      dtick: 0.5,
      gridcolor: "rgba(203,213,225,0.55)",
      zeroline: false,
      constrain: "domain",
    },
    yaxis: {
      title: { text: "◄ Liberaali   ·   ARVOT (Y, Z-piste)   ·   Konservatiivi ►", font: { size: 12, color: "#0F172A" }, standoff: 10 },
      range: [-1.88, 1.88],
      dtick: 0.5,
      gridcolor: "rgba(203,213,225,0.55)",
      zeroline: false,
      scaleanchor: "x",
      scaleratio: 1.0,
      constrain: "domain",
    },
    legend: {
      orientation: "h",
      yanchor: "top",
      y: -0.17,
      xanchor: "center",
      x: 0.5,
      font: { size: 11 },
      bgcolor: "rgba(255,255,255,0.95)",
      bordercolor: "rgba(203,213,225,0.7)",
      borderwidth: 1,
    },
    hovermode: "closest",
  };

  els.trajPlot.querySelector(".loading-placeholder")?.remove();
  window.Plotly.react(els.trajPlot, traces, layout, { responsive: true, displaylogo: false });

  if (!els.trajPlot.dataset.boundClick) {
    els.trajPlot.dataset.boundClick = "1";
    els.trajPlot.on("plotly_click", (evt) => {
      const code = evt?.points?.[0]?.customdata?.[0];
      if (code) {
        hState.focusParty = hState.focusParty === code ? "NONE" : code;
        els.focusSelect.value = hState.focusParty;
        renderHistoryViews();
      }
    });
  }
}

function renderAxisLines(targetEl, axisKey, titleText, yAxisLabel) {
  const scopeData = hState.data.scopes[hState.scope];
  const hasFocus = hState.focusParty !== "NONE";
  const tracked = hState.data.meta.tracked_parties;
  const traces = [];

  for (const code of tracked) {
    if (!hState.selectedParties.has(code)) continue;
    const pObj = scopeData.parties[code];
    if (!pObj) continue;
    const pts = getVisiblePoints(pObj);
    if (!pts.length) continue;

    const isFocus = !hasFocus || code === hState.focusParty;
    const isExactFocus = hasFocus && code === hState.focusParty;

    traces.push({
      type: "scatter",
      mode: isExactFocus ? "lines+markers+text" : "lines+markers",
      name: code,
      x: pts.map((p) => p.year),
      y: pts.map((p) => p[axisKey]),
      text: isExactFocus ? pts.map((p) => fmtSigned(p[axisKey])) : undefined,
      textposition: "top center",
      textfont: { size: 11, color: "#0F172A" },
      opacity: isFocus ? 1.0 : 0.25,
      line: { color: pObj.color, width: isExactFocus ? 4 : 2 },
      marker: { size: isExactFocus ? 9 : 6, color: pObj.color, line: { width: 1, color: "#0F172A" } },
      hovertemplate: `<b>${pObj.name} (${code})</b> · %{x}<br>${titleText}: %{y:+.2f} σ<extra></extra>`,
    });
  }

  const layout = {
    height: 340,
    margin: { l: 54, r: 18, t: 32, b: 44 },
    title: { text: titleText, font: { size: 13, color: "#0F172A" }, x: 0.02, xanchor: "left" },
    plot_bgcolor: "#F8FAFC",
    paper_bgcolor: "#FFFFFF",
    shapes: [
      { type: "line", x0: 2014.4, x1: 2023.6, y0: 0, y1: 0, line: { width: 1.3, dash: "dash", color: "rgba(100,116,139,0.55)" } },
    ],
    xaxis: {
      tickvals: YEARS,
      range: [2014.4, 2023.6],
      gridcolor: "rgba(203,213,225,0.45)",
    },
    yaxis: {
      title: { text: yAxisLabel, font: { size: 11, color: "#475569" } },
      range: [-1.75, 1.75],
      dtick: 0.5,
      gridcolor: "rgba(203,213,225,0.55)",
      zeroline: false,
    },
    showlegend: false,
    hovermode: "closest",
  };

  window.Plotly.react(targetEl, traces, layout, { responsive: true, displaylogo: false });
}

function renderFocusDistribution() {
  const scopeData = hState.data.scopes[hState.scope];
  const focusCode = hState.focusParty !== "NONE" && scopeData.parties[hState.focusParty] ? hState.focusParty : "KOK";
  const pObj = scopeData.parties[focusCode];
  if (!pObj) return;

  els.distHeading.textContent = `${pObj.name} (${pObj.party}) – ehdokkaiden arvojakauma (${scopeData.label})`;

  const yearColors = { 2015: "#94A3B8", 2019: "#3B82F6", 2023: pObj.color };
  const traces = [];

  for (const pt of pObj.points) {
    traces.push({
      type: "box",
      name: `${pt.year} (n=${pt.n})`,
      y: pt.y_dist,
      boxpoints: "all",
      jitter: 0.42,
      pointpos: 0,
      boxmean: true,
      fillcolor: "rgba(255,255,255,0.7)",
      line: { color: yearColors[pt.year] || pObj.color, width: 2 },
      marker: { color: yearColors[pt.year] || pObj.color, size: 5, opacity: 0.55 },
      hovertemplate: `${pObj.party} ${pt.year}<br>Arvoakseli (Y): %{y:+.2f} σ<extra></extra>`,
    });
  }

  const layout = {
    height: 360,
    margin: { l: 58, r: 18, t: 22, b: 44 },
    plot_bgcolor: "#F8FAFC",
    paper_bgcolor: "#FFFFFF",
    shapes: [
      {
        type: "line",
        xref: "paper",
        x0: 0,
        x1: 1,
        y0: 0,
        y1: 0,
        line: { width: 1.5, dash: "dash", color: "#64748B" },
      },
    ],
    annotations: [
      {
        xref: "paper",
        x: 0.99,
        y: 1.7,
        text: "Konservatiivinen (+)",
        showarrow: false,
        font: { size: 10, color: "#475569" },
        xanchor: "right",
      },
      {
        xref: "paper",
        x: 0.99,
        y: -1.7,
        text: "Liberaali (−)",
        showarrow: false,
        font: { size: 10, color: "#475569" },
        xanchor: "right",
      },
    ],
    yaxis: {
      title: { text: "Arvoakseli (Y, Z-piste)", font: { size: 11, color: "#475569" } },
      range: [-1.9, 1.9],
      dtick: 0.5,
      gridcolor: "rgba(203,213,225,0.55)",
      zeroline: false,
    },
    showlegend: false,
  };

  window.Plotly.react(els.distPlot, traces, layout, { responsive: true, displaylogo: false });
}

function renderAnchorQuestions() {
  const scopeData = hState.data.scopes[hState.scope];
  const focusCode = hState.focusParty !== "NONE" && scopeData.parties[hState.focusParty] ? hState.focusParty : "KOK";
  const pObj = scopeData.parties[focusCode];
  if (!pObj) return;

  els.anchorHeading.textContent = `Ankkuriväittämät 2019 → 2023: ${pObj.name} (${focusCode}) vs. kaikki ehdokkaat`;

  const anchors = scopeData.anchors || [];
  const labels = [];
  const p2019 = [];
  const p2023 = [];
  const all2023 = [];
  const custom = [];

  for (const a of anchors) {
    const pv = a.by_party[focusCode];
    if (!pv) continue;
    labels.push(a.label);
    p2019.push(pv.y2019);
    p2023.push(pv.y2023);
    all2023.push(a.all.y2023);
    custom.push([a.direction_hint, pv.delta, a.all.y2019, a.all.y2023, a.all.delta]);
  }

  const shapes = labels.map((lbl, idx) => ({
    type: "line",
    x0: p2019[idx],
    x1: p2023[idx],
    y0: lbl,
    y1: lbl,
    line: { color: pObj.color, width: 3 },
  }));

  const traces = [
    {
      type: "scatter",
      mode: "markers",
      name: `${focusCode} 2019`,
      x: p2019,
      y: labels,
      marker: { size: 11, color: "#FFFFFF", line: { color: pObj.color, width: 2.5 } },
      customdata: custom,
      hovertemplate: `<b>%{y}</b><br>${focusCode} 2019: %{x:.2f} / 5<br>%{customdata[0]}<extra></extra>`,
    },
    {
      type: "scatter",
      mode: "markers",
      name: `${focusCode} 2023`,
      x: p2023,
      y: labels,
      marker: { size: 12, color: pObj.color, symbol: "diamond", line: { color: "#0F172A", width: 1.5 } },
      customdata: custom,
      hovertemplate:
        `<b>%{y}</b><br>${focusCode} 2023: %{x:.2f} / 5 (muutos %{customdata[1]:+.2f})<br>` +
        `Kaikki ehdokkaat: %{customdata[2]:.2f} → %{customdata[3]:.2f} (%{customdata[4]:+.2f})<extra></extra>`,
    },
    {
      type: "scatter",
      mode: "markers",
      name: "Kaikki ehdokkaat 2023",
      x: all2023,
      y: labels,
      marker: { size: 8, color: "#94A3B8", symbol: "x" },
      hovertemplate: "<b>%{y}</b><br>Kaikki ehdokkaat 2023: %{x:.2f} / 5<extra></extra>",
    },
  ];

  const layout = {
    height: 360,
    margin: { l: 215, r: 20, t: 22, b: 64 },
    plot_bgcolor: "#F8FAFC",
    paper_bgcolor: "#FFFFFF",
    shapes,
    xaxis: {
      title: { text: "Keskiarvo (1 = täysin eri mieltä · 5 = täysin samaa mieltä)", font: { size: 11, color: "#475569" } },
      range: [1, 5],
      dtick: 1,
      gridcolor: "rgba(203,213,225,0.55)",
    },
    yaxis: {
      automargin: true,
      tickfont: { size: 11, color: "#0F172A" },
    },
    legend: {
      orientation: "h",
      yanchor: "top",
      y: -0.24,
      xanchor: "center",
      x: 0.5,
      font: { size: 11 },
    },
    hovermode: "closest",
  };

  window.Plotly.react(els.anchorPlot, traces, layout, { responsive: true, displaylogo: false });
}

function renderSummaryTable() {
  const scopeData = hState.data.scopes[hState.scope];
  const tracked = hState.data.meta.tracked_parties;
  const rows = [];

  for (const code of tracked) {
    const pObj = scopeData.parties[code];
    if (!pObj) continue;
    const byYr = new Map(pObj.points.map((p) => [p.year, p]));
    const first = pObj.points[0];
    const last = pObj.points[pObj.points.length - 1];
    rows.push({
      code,
      name: pObj.name,
      n23: byYr.get(2023)?.n ?? "–",
      x15: byYr.get(2015)?.x_z,
      x19: byYr.get(2019)?.x_z,
      x23: byYr.get(2023)?.x_z,
      dX: last.x_z - first.x_z,
      y15: byYr.get(2015)?.y_z,
      y19: byYr.get(2019)?.y_z,
      y23: byYr.get(2023)?.y_z,
      dY: last.y_z - first.y_z,
      consChange: `${first.cons_pct.toFixed(0)} % → ${last.cons_pct.toFixed(0)} %`,
    });
  }

  // Sort by conservative shift (dY descending) so shifts stand out clearly
  rows.sort((a, b) => b.dY - a.dY);

  const labels = [
    "Puolue",
    "Ehdokkaita (2023)",
    "Talous 2015",
    "Talous 2019",
    "Talous 2023",
    "Δ Talous",
    "Arvot 2015",
    "Arvot 2019",
    "Arvot 2023",
    "Δ Arvot",
    "Konservatiivipuoli (Y>0)",
  ];

  els.tableBody.replaceChildren();
  for (const r of rows) {
    const tr = document.createElement("tr");
    if (r.code === hState.focusParty) tr.className = "highlight-row";

    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = r.code;
    tr.append(th);

    const cells = [
      { text: r.name, num: false },
      { text: String(r.n23), num: true },
      { text: fmtSigned(r.x15), num: true },
      { text: fmtSigned(r.x19), num: true },
      { text: fmtSigned(r.x23), num: true },
      { text: fmtSigned(r.dX), num: true, bold: true },
      { text: fmtSigned(r.y15), num: true },
      { text: fmtSigned(r.y19), num: true },
      { text: fmtSigned(r.y23), num: true },
      { text: fmtSigned(r.dY), num: true, bold: true },
      { text: r.consChange, num: true },
    ];

    cells.forEach((cell, idx) => {
      const td = document.createElement("td");
      if (cell.num) td.className = "num";
      if (cell.bold) td.style.fontWeight = "700";
      td.dataset.label = labels[idx];
      td.textContent = cell.text;
      tr.append(td);
    });
    els.tableBody.append(tr);
  }
}

export function renderHistoryViews() {
  if (!hState.data || !els) return;
  renderKpis();
  renderTrajectoryPlot();
  renderAxisLines(els.econPlot, "x_z", "Talousakselin kehitys (2015–2023)", "Vasemmisto (−) … Oikeisto (+)");
  renderAxisLines(els.valPlot, "y_z", "Arvoakselin kehitys (2015–2023)", "Liberaali (−) … Konservatiivi (+)");
  renderFocusDistribution();
  renderAnchorQuestions();
  renderSummaryTable();
}

export function resizeHistoryPlots() {
  if (!els || !window.Plotly) return;
  for (const el of [els.trajPlot, els.econPlot, els.valPlot, els.distPlot, els.anchorPlot]) {
    if (el && el.data) {
      window.Plotly.Plots.resize(el);
    }
  }
}

function stopAnimation() {
  if (hState.animTimer) {
    clearInterval(hState.animTimer);
    hState.animTimer = null;
  }
  if (els?.playBtn) {
    els.playBtn.textContent = "▶ Toista 2015 → 2023";
  }
}

function bindHistoryControls() {
  for (const radio of els.scopeRadios) {
    radio.addEventListener("change", (e) => {
      hState.scope = e.target.value;
      renderPartyPills();
      renderFocusSelect();
      renderHistoryViews();
    });
  }

  els.focusSelect.addEventListener("change", (e) => {
    hState.focusParty = e.target.value;
    if (hState.focusParty !== "NONE") {
      hState.selectedParties.add(hState.focusParty);
      renderPartyPills();
    }
    renderHistoryViews();
  });

  els.yearSlider.addEventListener("input", (e) => {
    stopAnimation();
    hState.maxYear = YEARS[Number(e.target.value)];
    els.yearOutput.textContent = String(hState.maxYear);
    renderHistoryViews();
  });

  els.playBtn.addEventListener("click", () => {
    if (hState.animTimer) {
      stopAnimation();
      return;
    }
    let idx = 0;
    hState.maxYear = YEARS[0];
    els.yearSlider.value = "0";
    els.yearOutput.textContent = String(hState.maxYear);
    els.playBtn.textContent = "■ Pysäytä";
    renderHistoryViews();

    hState.animTimer = setInterval(() => {
      idx++;
      if (idx >= YEARS.length) {
        stopAnimation();
        return;
      }
      hState.maxYear = YEARS[idx];
      els.yearSlider.value = String(idx);
      els.yearOutput.textContent = String(hState.maxYear);
      renderHistoryViews();
    }, 1150);
  });
}

export async function ensureHistoryLoaded() {
  if (initialized) {
    requestAnimationFrame(() => resizeHistoryPlots());
    return;
  }
  els = getElements();
  bindHistoryControls();

  try {
    const resp = await fetch("/history.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    hState.data = await resp.json();
    initialized = true;
    els.methodologyText.textContent = hState.data.meta.methodology;
    renderPartyPills();
    renderFocusSelect();
    renderHistoryViews();
  } catch (err) {
    els.trajPlot.textContent = `Virhe ladattaessa historiadataa: ${err.message}`;
  }
}
