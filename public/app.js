import { ensureHistoryLoaded, resizeHistoryPlots } from "/history.js";
import { ensureVaalikone2Loaded, resizeVaalikone2Plots } from "/vaalikone2.js";
import { ensure3DLoaded, resize3DPlots } from "/explorer3d.js";
import { ensureIdentityLoaded, resizeIdentityPlots } from "/identity.js";

const LIKERT_LABELS = {
  1: "1 – Täysin eri mieltä",
  2: "2 – Jokseenkin eri mieltä",
  3: "3 – Ei samaa eikä eri mieltä",
  4: "4 – Jokseenkin samaa mieltä",
  5: "5 – Täysin samaa mieltä",
};

const state = {
  data: null,
  coordMode: "hybrid",
  alpha: 0.6,
  showEllipses: true,
  showShifts: true,
  maxShiftArrows: 35,
  selectedParties: new Set(),
  onlyWithText: false,
  onlyIncumbents: false,
  searchQuery: "",
  selectedCandidateId: null,
};

const els = {
  alphaSlider: document.getElementById("alpha-slider"),
  alphaValue: document.getElementById("alpha-value"),
  showEllipses: document.getElementById("show-ellipses"),
  showShifts: document.getElementById("show-shifts"),
  maxArrowsSlider: document.getElementById("max-arrows-slider"),
  maxArrowsValue: document.getElementById("max-arrows-value"),
  partyPills: document.getElementById("party-pills"),
  btnMajorParties: document.getElementById("btn-major-parties"),
  btnAllParties: document.getElementById("btn-all-parties"),
  btnClearParties: document.getElementById("btn-clear-parties"),
  onlyWithText: document.getElementById("only-with-text"),
  onlyIncumbents: document.getElementById("only-incumbents"),
  searchInput: document.getElementById("search-input"),
  metricCount: document.getElementById("metric-count"),
  metricTextPct: document.getElementById("metric-text-pct"),
  metricShift: document.getElementById("metric-shift"),
  metricTopName: document.getElementById("metric-top-name"),
  metricTopDelta: document.getElementById("metric-top-delta"),
  emptyAlert: document.getElementById("empty-alert"),
  workspaceSections: document.getElementById("workspace-sections"),
  compassPlot: document.getElementById("compass-plot"),
  partySummaryTbody: document.getElementById("party-summary-tbody"),
  candidateSelect: document.getElementById("candidate-select"),
  inspectorProfile: document.getElementById("inspector-profile"),
  inspectorQuotes: document.getElementById("inspector-quotes"),
};

function clamp(val, min = -1, max = 1) {
  return Math.max(min, Math.min(max, val));
}

function fmtSigned(val) {
  const n = Number(val);
  const absFixed = Math.abs(n).toFixed(2);
  if (absFixed === "0.00") return "+0.00";
  return (n >= 0 ? "+" : "-") + absFixed;
}

function hexToRgba(hex, opacity = 0.14) {
  const clean = (hex || "#7F7F7F").replace("#", "");
  if (clean.length !== 6) return `rgba(127, 127, 127, ${opacity})`;
  const r = parseInt(clean.slice(0, 2), 16);
  const g = parseInt(clean.slice(2, 4), 16);
  const b = parseInt(clean.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${opacity})`;
}

/**
 * 2D confidence ellipse matching NumPy's 2x2 symmetric covariance eigendecomposition.
 */
function computeConfidenceEllipse(xs, ys, nStd = 1.15, numPoints = 60) {
  const n = xs.length;
  if (n < 4) return null;
  const meanX = xs.reduce((a, b) => a + b, 0) / n;
  const meanY = ys.reduce((a, b) => a + b, 0) / n;

  let cxx = 0;
  let cyy = 0;
  let cxy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - meanX;
    const dy = ys[i] - meanY;
    cxx += dx * dx;
    cyy += dy * dy;
    cxy += dx * dy;
  }
  const denom = Math.max(1, n - 1);
  cxx /= denom;
  cyy /= denom;
  cxy /= denom;

  const trace = cxx + cyy;
  const det = cxx * cyy - cxy * cxy;
  const disc = Math.sqrt(Math.max(0, (trace * trace) / 4 - det));
  const l1 = Math.max(1e-4, trace / 2 + disc);
  const l2 = Math.max(1e-4, trace / 2 - disc);

  let vx1, vy1;
  if (Math.abs(cxy) > 1e-10) {
    vx1 = l1 - cyy;
    vy1 = cxy;
  } else if (cxx >= cyy) {
    vx1 = 1;
    vy1 = 0;
  } else {
    vx1 = 0;
    vy1 = 1;
  }
  const norm = Math.hypot(vx1, vy1) || 1;
  vx1 /= norm;
  vy1 /= norm;
  const vx2 = -vy1;
  const vy2 = vx1;

  const r1 = Math.sqrt(l1) * nStd;
  const r2 = Math.sqrt(l2) * nStd;

  const ex = [];
  const ey = [];
  for (let i = 0; i <= numPoints; i++) {
    const t = (2 * Math.PI * i) / numPoints;
    const u = r1 * Math.cos(t);
    const v = r2 * Math.sin(t);
    ex.push(clamp(meanX + vx1 * u + vx2 * v));
    ey.push(clamp(meanY + vy1 * u + vy2 * v));
  }
  return { ex, ey, meanX, meanY };
}

function getEffectiveAlpha() {
  if (state.coordMode === "num") return 1.0;
  if (state.coordMode === "qual") return 0.0;
  return state.alpha;
}

function getFilteredCandidates() {
  const effAlpha = getEffectiveAlpha();
  const q = state.searchQuery.trim().toLowerCase();

  return state.data.candidates
    .filter((c) => {
      if (state.selectedParties.size > 0 && !state.selectedParties.has(c.party)) return false;
      if (state.onlyWithText && !c.has_text) return false;
      if (state.onlyIncumbents && !c.incumbent) return false;
      if (q) {
        const hay = `${c.name} ${c.party_name} ${c.summary} ${c.themes.join(" ")}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    })
    .map((c) => {
      const plotX = c.has_text ? clamp(effAlpha * c.x_num + (1 - effAlpha) * c.x_qual) : c.x_num;
      const plotY = c.has_text ? clamp(effAlpha * c.y_num + (1 - effAlpha) * c.y_qual) : c.y_num;
      return { ...c, plotX, plotY };
    });
}

function renderPartyPills() {
  const ordered = state.data.meta.ordered_parties;
  const colorByParty = new Map();
  for (const c of state.data.candidates) {
    if (!colorByParty.has(c.party)) colorByParty.set(c.party, c.color);
  }

  els.partyPills.replaceChildren();
  for (const party of ordered) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "party-pill" + (state.selectedParties.has(party) ? " active" : "");
    btn.setAttribute("aria-pressed", String(state.selectedParties.has(party)));

    const dot = document.createElement("span");
    dot.className = "party-pill-dot";
    dot.style.backgroundColor = colorByParty.get(party) || "#7F7F7F";

    const label = document.createElement("span");
    label.textContent = party;

    btn.append(dot, label);
    btn.addEventListener("click", () => {
      if (state.selectedParties.has(party)) {
        state.selectedParties.delete(party);
      } else {
        state.selectedParties.add(party);
      }
      renderPartyPills();
      renderAll();
    });
    els.partyPills.append(btn);
  }
}

function renderMetrics(filtered) {
  const total = state.data.meta.total_candidates;
  els.metricCount.textContent = `${filtered.length} / ${total}`;

  const withText = filtered.filter((c) => c.has_text);
  const pct = filtered.length ? ((withText.length / filtered.length) * 100).toFixed(1) : "0.0";
  els.metricTextPct.textContent = `${withText.length} (${pct} %)`;

  if (withText.length) {
    const meanShift = withText.reduce((acc, c) => acc + c.shift, 0) / withText.length;
    els.metricShift.textContent = meanShift.toFixed(2);
  } else {
    els.metricShift.textContent = "–";
  }

  if (filtered.length) {
    const top = [...filtered].sort((a, b) => b.shift - a.shift)[0];
    els.metricTopName.textContent = `${top.name} (${top.party})`;
    els.metricTopDelta.textContent = `↑ ||Δ|| = ${top.shift.toFixed(2)}`;
  } else {
    els.metricTopName.textContent = "–";
    els.metricTopDelta.textContent = "";
  }
}

function renderCompass(filtered) {
  const ordered = state.data.meta.ordered_parties;
  const byParty = new Map();
  for (const c of filtered) {
    if (!byParty.has(c.party)) byParty.set(c.party, []);
    byParty.get(c.party).push(c);
  }
  const partiesSorted = ordered.filter((p) => byParty.has(p));

  const traces = [];
  const annotations = [
    {
      x: -1.04,
      y: 1.04,
      text: "↖ Vasemmisto · Konservatiivi",
      showarrow: false,
      font: { size: 11, color: "#475569" },
      bgcolor: "rgba(248, 250, 252, 0.88)",
      borderpad: 3,
      xanchor: "left",
      yanchor: "top",
    },
    {
      x: 1.04,
      y: 1.04,
      text: "Oikeisto · Konservatiivi ↗",
      showarrow: false,
      font: { size: 11, color: "#475569" },
      bgcolor: "rgba(248, 250, 252, 0.88)",
      borderpad: 3,
      xanchor: "right",
      yanchor: "top",
    },
    {
      x: -1.04,
      y: -1.04,
      text: "↙ Vasemmisto · Liberaali",
      showarrow: false,
      font: { size: 11, color: "#475569" },
      bgcolor: "rgba(248, 250, 252, 0.88)",
      borderpad: 3,
      xanchor: "left",
      yanchor: "bottom",
    },
    {
      x: 1.04,
      y: -1.04,
      text: "Oikeisto · Liberaali ↘",
      showarrow: false,
      font: { size: 11, color: "#475569" },
      bgcolor: "rgba(248, 250, 252, 0.88)",
      borderpad: 3,
      xanchor: "right",
      yanchor: "bottom",
    },
  ];

  // 1. Party ellipses & centroids
  if (state.showEllipses) {
    for (const party of partiesSorted) {
      const group = byParty.get(party);
      if (group.length < 4) continue;
      const color = group[0].color;
      const xs = group.map((c) => c.plotX);
      const ys = group.map((c) => c.plotY);
      const ell = computeConfidenceEllipse(xs, ys, 1.15);
      if (ell) {
        traces.push({
          type: "scatter",
          mode: "lines",
          x: ell.ex,
          y: ell.ey,
          fill: "toself",
          fillcolor: hexToRgba(color, 0.12),
          line: { color: hexToRgba(color, 0.48), width: 1.2, dash: "dot" },
          name: `${party} alue`,
          legendgroup: party,
          showlegend: false,
          hoverinfo: "skip",
        });

        traces.push({
          type: "scatter",
          mode: "markers",
          x: [ell.meanX],
          y: [ell.meanY],
          marker: {
            size: 14,
            color,
            symbol: "diamond",
            line: { width: 2, color: "#111827" },
            opacity: 0.95,
          },
          name: `${party} painopiste`,
          legendgroup: party,
          showlegend: false,
          hovertemplate:
            `<b>${party} – Puolueen painopiste</b><br>` +
            `Ehdokkaita: ${group.length}<br>` +
            `X (Talous): ${fmtSigned(ell.meanX)}<br>` +
            `Y (Arvot): ${fmtSigned(ell.meanY)}<extra></extra>`,
        });

        annotations.push({
          x: ell.meanX,
          y: ell.meanY,
          text: `<b>${party}</b>`,
          showarrow: false,
          yshift: 16,
          font: { size: 10, color: "#0F172A" },
          bgcolor: "rgba(255, 255, 255, 0.90)",
          bordercolor: color,
          borderwidth: 1.5,
          borderpad: 2,
        });
      }
    }
  }

  // 2. Candidate scatter points by party
  for (const party of partiesSorted) {
    const group = byParty.get(party);
    const color = group[0].color;
    traces.push({
      type: "scatter",
      mode: "markers",
      name: `${party} (${group.length})`,
      legendgroup: party,
      x: group.map((c) => c.plotX),
      y: group.map((c) => c.plotY),
      marker: {
        size: group.map((c) => (c.id === state.selectedCandidateId ? 15 : 9)),
        color,
        symbol: group.map((c) => (c.has_text ? "circle" : "circle-open")),
        opacity: 0.88,
        line: {
          width: group.map((c) => (c.id === state.selectedCandidateId ? 2.8 : 1.0)),
          color: group.map((c) => (c.id === state.selectedCandidateId ? "#111827" : "#FFFFFF")),
        },
      },
      customdata: group.map((c) => [
        c.id,
        c.name,
        c.party_name,
        c.num ?? "-",
        fmtSigned(c.x_num),
        fmtSigned(c.y_num),
        fmtSigned(c.x_qual),
        fmtSigned(c.y_qual),
        c.shift.toFixed(2),
        c.style || "–",
        c.has_text ? "" : "Ei sanallisia perusteluita",
      ]),
      hovertemplate:
        "<b>%{customdata[1]}</b> (nro %{customdata[3]})<br>" +
        "Puolue: %{customdata[2]}<br>" +
        "Koordinaatti: X=%{x:+.2f}, Y=%{y:+.2f}<br>" +
        "Numeerinen: (%{customdata[4]}, %{customdata[5]}) | " +
        "Laadullinen: (%{customdata[6]}, %{customdata[7]})<br>" +
        "Siirtymä ||Δ||: %{customdata[8]} · Tyyli: %{customdata[9]}<br>" +
        "<b>%{customdata[10]}</b><extra></extra>",
    });
  }

  // 3. Shift vectors
  if (state.showShifts) {
    const withText = filtered.filter((c) => c.has_text).sort((a, b) => b.shift - a.shift);
    const selected = filtered.find((c) => c.id === state.selectedCandidateId && c.has_text);
    const chosen = [];
    const seen = new Set();
    if (selected) {
      chosen.push(selected);
      seen.add(selected.id);
    }
    for (const c of withText) {
      if (chosen.length >= state.maxShiftArrows) break;
      if (!seen.has(c.id)) {
        chosen.push(c);
        seen.add(c.id);
      }
    }
    for (const c of chosen) {
      if (Math.hypot(c.x_qual - c.x_num, c.y_qual - c.y_num) < 0.02) continue;
      const isSel = c.id === state.selectedCandidateId;
      annotations.push({
        x: c.x_qual,
        y: c.y_qual,
        ax: c.x_num,
        ay: c.y_num,
        xref: "x",
        yref: "y",
        axref: "x",
        ayref: "y",
        text: "",
        showarrow: true,
        arrowhead: 2,
        arrowsize: 1.1,
        arrowwidth: isSel ? 2.4 : 1.5,
        arrowcolor: isSel ? "#111827" : "rgba(30, 41, 59, 0.62)",
      });
    }
  }

  // 4. Selected candidate callout pin (klikkaamalla nimeä valinta poistuu)
  const sel = filtered.find((c) => c.id === state.selectedCandidateId);
  if (sel) {
    const axOffset = sel.plotX > 0.62 ? -75 : sel.plotX < -0.62 ? 75 : 0;
    annotations.push({
      name: "selected-candidate-pin",
      x: sel.plotX,
      y: sel.plotY,
      text: `<b>${sel.name} (${sel.party})</b>  ×`,
      hovertext: "Klikkaa poistaaksesi valinnan",
      captureevents: true,
      showarrow: true,
      arrowhead: 2,
      ax: axOffset,
      ay: sel.plotY > 0.72 ? 34 : -34,
      bgcolor: "rgba(17, 24, 39, 0.92)",
      font: { color: "#FFFFFF", size: 12 },
      bordercolor: sel.color,
      borderwidth: 2,
      borderpad: 4,
    });
  }

  const layout = {
    height: 700,
    margin: { l: 64, r: 24, t: 20, b: 130 },
    font: { family: "Raleway, Arial, sans-serif", color: "#4D4D4D" },
    plot_bgcolor: "#F5F5F5",
    paper_bgcolor: "#FFFFFF",
    shapes: [
      {
        type: "line",
        x0: -1.08,
        x1: 1.08,
        y0: 0,
        y1: 0,
        line: { width: 1.5, color: "#A6A6A6" },
      },
      {
        type: "line",
        x0: 0,
        x1: 0,
        y0: -1.08,
        y1: 1.08,
        line: { width: 1.5, color: "#A6A6A6" },
      },
    ],
    annotations,
    xaxis: {
      title: {
        text: "◄ Vasemmisto (-1)   ·   TALOUS (X)   ·   Oikeisto (+1) ►",
        font: { size: 12, color: "#000000" },
        standoff: 10,
      },
      range: [-1.08, 1.08],
      dtick: 0.5,
      gridcolor: "#D2D2D2",
      zeroline: false,
      constrain: "domain",
    },
    yaxis: {
      title: {
        text: "◄ Liberaali / GAL (-1)   ·   ARVOT (Y)   ·   Konservatiivi / TAN (+1) ►",
        font: { size: 12, color: "#000000" },
        standoff: 10,
      },
      range: [-1.08, 1.08],
      dtick: 0.5,
      gridcolor: "#D2D2D2",
      zeroline: false,
      scaleanchor: "x",
      scaleratio: 1.0,
      constrain: "domain",
    },
    legend: {
      title: { text: "Puolueet: ", font: { size: 12, color: "#000000" } },
      orientation: "h",
      yanchor: "top",
      y: -0.16,
      xanchor: "center",
      x: 0.5,
      font: { size: 11, color: "#4D4D4D" },
      bgcolor: "#FFFFFF",
      bordercolor: "#D2D2D2",
      borderwidth: 1,
      itemsizing: "constant",
    },
    hovermode: "closest",
  };

  const config = {
    responsive: true,
    displaylogo: false,
    modeBarButtonsToRemove: ["lasso2d", "select2d"],
  };

  els.compassPlot.querySelector(".loading-placeholder")?.remove();
  window.Plotly.react(els.compassPlot, traces, layout, config);

  if (!els.compassPlot.dataset.boundClick) {
    els.compassPlot.dataset.boundClick = "1";
    els.compassPlot.on("plotly_click", (evt) => {
      const pt = evt?.points?.[0];
      const cid = pt?.customdata?.[0];
      if (cid) {
        const clickedId = Number(cid);
        state.selectedCandidateId = state.selectedCandidateId === clickedId ? null : clickedId;
        renderAll();
      }
    });
    els.compassPlot.on("plotly_clickannotation", (evt) => {
      if (evt?.annotation?.name === "selected-candidate-pin") {
        state.selectedCandidateId = null;
        renderAll();
      }
    });
  }
}

function renderPartySummaryTable(filtered) {
  const byParty = new Map();
  for (const c of filtered) {
    if (!byParty.has(c.party)) byParty.set(c.party, []);
    byParty.get(c.party).push(c);
  }

  const rows = [];
  for (const [party, group] of byParty.entries()) {
    const avg = (fn) => group.reduce((s, c) => s + fn(c), 0) / group.length;
    rows.push({
      party,
      party_name: group[0].party_name,
      count: group.length,
      textPct: (group.filter((c) => c.has_text).length / group.length) * 100,
      xNum: avg((c) => c.x_num),
      xQual: avg((c) => c.x_qual),
      xPlot: avg((c) => c.plotX),
      yNum: avg((c) => c.y_num),
      yQual: avg((c) => c.y_qual),
      yPlot: avg((c) => c.plotY),
      shift: avg((c) => c.shift),
    });
  }
  rows.sort((a, b) => a.xPlot - b.xPlot);

  els.partySummaryTbody.replaceChildren();
  const labels = [
    "Puolue",
    "Ehdokkaita",
    "Perusteluita (%)",
    "Talous (numerot)",
    "Talous (tekstit)",
    "Talous (kartalla)",
    "Arvot (numerot)",
    "Arvot (tekstit)",
    "Arvot (kartalla)",
    "Keskisiirtymä",
  ];

  for (const r of rows) {
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = r.party;
    tr.append(th);

    const cells = [
      { text: r.party_name, num: false },
      { text: String(r.count), num: true },
      { text: `${r.textPct.toFixed(1)} %`, num: true },
      { text: r.xNum.toFixed(2), num: true },
      { text: r.xQual.toFixed(2), num: true },
      { text: r.xPlot.toFixed(2), num: true },
      { text: r.yNum.toFixed(2), num: true },
      { text: r.yQual.toFixed(2), num: true },
      { text: r.yPlot.toFixed(2), num: true },
      { text: r.shift.toFixed(2), num: true },
    ];

    cells.forEach((cell, idx) => {
      const td = document.createElement("td");
      if (cell.num) td.className = "num";
      td.dataset.label = labels[idx];
      td.textContent = cell.text;
      tr.append(td);
    });
    els.partySummaryTbody.append(tr);
  }
}

function renderCandidateSelect(filtered) {
  const sorted = [...filtered].sort(
    (a, b) =>
      a.party.localeCompare(b.party, "fi") ||
      a.last_name.localeCompare(b.last_name, "fi") ||
      a.first_name.localeCompare(b.first_name, "fi")
  );

  els.candidateSelect.replaceChildren();
  const emptyOpt = document.createElement("option");
  emptyOpt.value = "";
  emptyOpt.textContent = "— Ei valittua ehdokasta —";
  if (state.selectedCandidateId === null) emptyOpt.selected = true;
  els.candidateSelect.append(emptyOpt);

  for (const c of sorted) {
    const opt = document.createElement("option");
    opt.value = String(c.id);
    const badge = c.has_text ? "" : " · Ei perusteluita";
    opt.textContent = `${c.name} (${c.party}, nro ${c.num ?? "-"})${badge}`;
    if (c.id === state.selectedCandidateId) opt.selected = true;
    els.candidateSelect.append(opt);
  }
}

function createMetaLine(label, value) {
  const frag = document.createDocumentFragment();
  frag.append(document.createTextNode(`${label}: `));
  const b = document.createElement("strong");
  b.textContent = value || "–";
  frag.append(b);
  return frag;
}

function renderInspector(candidate) {
  els.inspectorProfile.replaceChildren();
  els.inspectorQuotes.replaceChildren();
  if (!candidate) {
    const hint = document.createElement("div");
    hint.className = "empty-inspector-hint";
    hint.textContent =
      "Ei valittua ehdokasta. Klikkaa ehdokkaan pistettä nelikentässä tai valitse nimi yllä olevasta listasta nähdäksesi tarkemman profiilin ja perustelut.";
    els.inspectorProfile.append(hint);
    return;
  }

  // Left column: banner + coordinates + qualitative profile
  const banner = document.createElement("div");
  banner.className = "candidate-banner";
  banner.style.borderLeftColor = candidate.color;

  const partyLine = document.createElement("div");
  partyLine.className = "candidate-party-line";
  partyLine.style.color = candidate.color;
  partyLine.textContent = `${candidate.party_name} (${candidate.party}) · Äänestysnumero ${candidate.num ?? "-"}`;

  const nameRow = document.createElement("div");
  nameRow.className = "candidate-name-row";

  const nameBtn = document.createElement("button");
  nameBtn.type = "button";
  nameBtn.className = "candidate-name-btn";
  nameBtn.title = "Klikkaa poistaaksesi valinnan";
  nameBtn.textContent = candidate.name;
  nameBtn.addEventListener("click", () => {
    state.selectedCandidateId = null;
    renderAll();
  });

  const deselectHint = document.createElement("span");
  deselectHint.className = "deselect-hint";
  deselectHint.textContent = "× Poista valinta";
  nameBtn.append(deselectHint);
  nameRow.append(nameBtn);

  const metaEl = document.createElement("div");
  metaEl.className = "candidate-meta";
  metaEl.append(
    createMetaLine("Ikä", candidate.age != null ? String(candidate.age) : "–"),
    document.createTextNode(" · "),
    createMetaLine("Ammatti", candidate.occupation || "–"),
    document.createTextNode(" · "),
    createMetaLine("Koulutus", candidate.education || "–"),
    document.createElement("br"),
    createMetaLine("Poliittinen tausta", candidate.experience || "–")
  );

  banner.append(partyLine, nameRow, metaEl);
  els.inspectorProfile.append(banner);

  if (!candidate.has_text) {
    const warn = document.createElement("div");
    warn.className = "alert-box";
    warn.textContent = "Ei sanallisia perusteluita — ehdokas on vastannut vain numeroilla (X_total = X_num).";
    els.inspectorProfile.append(warn);
  }

  let activeLabel = `Hybridi (α=${state.alpha.toFixed(2)})`;
  if (state.coordMode === "num") activeLabel = "Valittu · Num.";
  if (state.coordMode === "qual") activeLabel = "Valittu · Laad.";

  const coordGrid = document.createElement("div");
  coordGrid.className = "coord-cards";

  const makeCoordCard = (title, x, y, extra, isActive = false, muted = false) => {
    const card = document.createElement("div");
    card.className = "coord-card" + (isActive ? " active" : "");

    const t = document.createElement("div");
    t.className = "coord-card-title";
    t.textContent = title;

    const v = document.createElement("div");
    v.className = "coord-card-values";
    v.append(document.createTextNode(`X: ${fmtSigned(x)}`), document.createElement("br"), document.createTextNode(`Y: ${fmtSigned(y)}`));

    card.append(t, v);
    if (extra) {
      const b = document.createElement("div");
      b.className = "coord-card-badge" + (muted ? " muted" : "");
      b.textContent = extra;
      card.append(b);
    }
    return card;
  };

  coordGrid.append(
    makeCoordCard("Numeerinen", candidate.x_num, candidate.y_num),
    makeCoordCard(
      "Laadullinen",
      candidate.x_qual,
      candidate.y_qual,
      candidate.has_text ? `Δ = ${candidate.shift.toFixed(2)}` : "Ei tekstiä",
      false,
      !candidate.has_text
    ),
    makeCoordCard(activeLabel, candidate.plotX, candidate.plotY, null, true)
  );
  els.inspectorProfile.append(coordGrid);

  const profHeading = document.createElement("h3");
  profHeading.className = "sub-heading";
  profHeading.textContent = "Laadullinen profiili ja retoriikka";
  els.inspectorProfile.append(profHeading);

  const callout = document.createElement("div");
  callout.className = "summary-callout";
  callout.textContent = candidate.summary || "Ei tiivistelmää.";
  els.inspectorProfile.append(callout);

  const styleP = document.createElement("p");
  styleP.className = "profile-field";
  const styleStrong = document.createElement("strong");
  styleStrong.textContent = "Retorinen tyyli: ";
  const styleTag = document.createElement("span");
  styleTag.className = "style-tag";
  styleTag.textContent = candidate.style || "–";
  styleP.append(styleStrong, styleTag);
  els.inspectorProfile.append(styleP);

  const nuanceP = document.createElement("p");
  nuanceP.className = "profile-field";
  const nuanceStrong = document.createElement("strong");
  nuanceStrong.textContent = "Ristiriidat / vivahteet: ";
  nuanceP.append(nuanceStrong, document.createTextNode(candidate.nuances || "–"));
  els.inspectorProfile.append(nuanceP);

  if (candidate.themes?.length) {
    const themeLabel = document.createElement("div");
    themeLabel.className = "profile-field";
    const strong = document.createElement("strong");
    strong.textContent = "Keskeiset teemat:";
    themeLabel.append(strong);
    els.inspectorProfile.append(themeLabel);

    const badges = document.createElement("div");
    badges.className = "theme-badges";
    for (const theme of candidate.themes) {
      const span = document.createElement("span");
      span.className = "theme-badge";
      span.textContent = `#${theme}`;
      badges.append(span);
    }
    els.inspectorProfile.append(badges);
  }

  if (candidate.promises?.length) {
    const det = document.createElement("details");
    det.className = "disclosure-card";
    const sum = document.createElement("summary");
    sum.textContent = `Vaalilupaukset (${candidate.promises.length})`;
    const body = document.createElement("div");
    body.className = "disclosure-body";
    const ol = document.createElement("ol");
    ol.className = "promise-list";
    for (const p of candidate.promises) {
      const li = document.createElement("li");
      li.textContent = p;
      ol.append(li);
    }
    body.append(ol);
    det.append(sum, body);
    els.inspectorProfile.append(det);
  }

  // Right column: themed open-answer quotes
  const quotesHeading = document.createElement("h3");
  quotesHeading.className = "sub-heading";
  quotesHeading.textContent = "Suorat lainaukset avoimista perusteluista teemoittain";
  els.inspectorQuotes.append(quotesHeading);

  if (!candidate.explanations?.length) {
    const empty = document.createElement("p");
    empty.className = "scale-caption";
    empty.textContent = "Ehdokas ei ole kirjoittanut avoimia perusteluita vaalikonekysymyksiin.";
    els.inspectorQuotes.append(empty);
    return;
  }

  const byCat = new Map();
  for (const [qid, answer, explanation] of candidate.explanations) {
    const qMeta = state.data.questions[qid] || { cat: "Yleinen", text: `Kysymys ${qid}` };
    if (!byCat.has(qMeta.cat)) byCat.set(qMeta.cat, []);
    byCat.get(qMeta.cat).push({ qid, text: qMeta.text, answer, explanation });
  }

  const accordion = document.createElement("div");
  accordion.className = "quote-accordion";

  let catIdx = 0;
  for (const [catName, items] of byCat.entries()) {
    const det = document.createElement("details");
    if (catIdx === 0) det.open = true;

    const sum = document.createElement("summary");
    sum.textContent = `${catName} (${items.length} perustelua)`;

    const body = document.createElement("div");
    body.className = "disclosure-body";

    for (const item of items) {
      const wrap = document.createElement("div");
      wrap.className = "quote-item";

      const qEl = document.createElement("div");
      qEl.className = "quote-question";
      qEl.textContent = `Q${item.qid}: ${item.text}`;

      const ansEl = document.createElement("div");
      ansEl.className = "quote-answer";
      ansEl.textContent = LIKERT_LABELS[item.answer] || `Vastaus: ${item.answer ?? "–"}`;

      const bq = document.createElement("blockquote");
      bq.className = "quote-text";
      bq.textContent = `”${item.explanation}”`;

      wrap.append(qEl, ansEl, bq);
      body.append(wrap);
    }

    det.append(sum, body);
    accordion.append(det);
    catIdx++;
  }
  els.inspectorQuotes.append(accordion);
}

function renderAll() {
  const filtered = getFilteredCandidates();
  renderMetrics(filtered);

  if (filtered.length === 0) {
    els.emptyAlert.hidden = false;
    els.workspaceSections.hidden = true;
    return;
  }

  els.emptyAlert.hidden = true;
  els.workspaceSections.hidden = false;

  const available = new Set(filtered.map((c) => c.id));
  if (state.selectedCandidateId !== null && !available.has(state.selectedCandidateId)) {
    state.selectedCandidateId = null;
  }

  renderCompass(filtered);
  renderPartySummaryTable(filtered);
  renderCandidateSelect(filtered);

  const selected =
    state.selectedCandidateId !== null
      ? filtered.find((c) => c.id === state.selectedCandidateId)
      : null;
  renderInspector(selected);
}

function bindControls() {
  for (const radio of document.querySelectorAll('input[name="coord-mode"]')) {
    radio.addEventListener("change", (e) => {
      state.coordMode = e.target.value;
      els.alphaSlider.disabled = state.coordMode !== "hybrid";
      renderAll();
    });
  }

  els.alphaSlider.addEventListener("input", (e) => {
    state.alpha = parseFloat(e.target.value);
    els.alphaValue.textContent = state.alpha.toFixed(2);
    renderAll();
  });

  els.showEllipses.addEventListener("change", (e) => {
    state.showEllipses = e.target.checked;
    renderAll();
  });

  els.showShifts.addEventListener("change", (e) => {
    state.showShifts = e.target.checked;
    els.maxArrowsSlider.disabled = !state.showShifts;
    renderAll();
  });

  els.maxArrowsSlider.addEventListener("input", (e) => {
    state.maxShiftArrows = parseInt(e.target.value, 10);
    els.maxArrowsValue.textContent = String(state.maxShiftArrows);
    renderAll();
  });

  els.btnMajorParties.addEventListener("click", () => {
    state.selectedParties = new Set(state.data.meta.default_parties);
    renderPartyPills();
    renderAll();
  });

  els.btnAllParties.addEventListener("click", () => {
    state.selectedParties = new Set(state.data.meta.ordered_parties);
    renderPartyPills();
    renderAll();
  });

  els.btnClearParties.addEventListener("click", () => {
    state.selectedParties.clear();
    renderPartyPills();
    renderAll();
  });

  els.onlyWithText.addEventListener("change", (e) => {
    state.onlyWithText = e.target.checked;
    renderAll();
  });

  els.onlyIncumbents.addEventListener("change", (e) => {
    state.onlyIncumbents = e.target.checked;
    renderAll();
  });

  els.searchInput.addEventListener("input", (e) => {
    state.searchQuery = e.target.value;
    renderAll();
  });

  els.candidateSelect.addEventListener("change", (e) => {
    state.selectedCandidateId = e.target.value ? Number(e.target.value) : null;
    renderAll();
  });

  // Välilehdet (Nelikenttä 2023 | Puolueiden muutos 2015–2023 | Liberaali vaalikone | 3D Arvokuutio | Identiteetti vs. Argumentaatio | Data & Menetelmät)
  const appShell = document.querySelector(".app-shell");
  const tabs = [
    document.getElementById("tab-compass"),
    document.getElementById("tab-history"),
    document.getElementById("tab-vaalikone2"),
    document.getElementById("tab-3d"),
    document.getElementById("tab-identity"),
    document.getElementById("tab-methods"),
  ];
  const panels = [
    document.getElementById("panel-compass"),
    document.getElementById("panel-history"),
    document.getElementById("panel-vaalikone2"),
    document.getElementById("panel-3d"),
    document.getElementById("panel-identity"),
    document.getElementById("panel-methods"),
  ];
  const tabHashes = ["#nelikentta", "#muutos", "#liberaali-vaalikone", "#3d", "#identiteetti", "#menetelmat"];

  const activateTab = async (idx) => {
    tabs.forEach((tab, i) => {
      const active = i === idx;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      panels[i].hidden = !active;
    });
    tabs[idx]?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
    const isFullWidth = idx !== 0;
    appShell.classList.toggle("history-mode", isFullWidth);
    if (idx === 1) {
      await ensureHistoryLoaded();
      requestAnimationFrame(() => resizeHistoryPlots());
    } else if (idx === 2) {
      await ensureVaalikone2Loaded(state.data?.candidates || null);
      requestAnimationFrame(() => resizeVaalikone2Plots());
    } else if (idx === 3) {
      await ensure3DLoaded();
      requestAnimationFrame(() => resize3DPlots());
    } else if (idx === 4) {
      await ensureIdentityLoaded();
      requestAnimationFrame(() => resizeIdentityPlots());
    } else if (idx === 0 && els.compassPlot?.data) {
      requestAnimationFrame(() => window.Plotly.Plots.resize(els.compassPlot));
    }
  };

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => {
      activateTab(idx);
      history.replaceState(null, "", tabHashes[idx]);
    });
    tab.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        const nextIdx = (idx + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length;
        tabs[nextIdx].focus();
      } else if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        activateTab(idx);
        history.replaceState(null, "", tabHashes[idx]);
      }
    });
  });

  document.querySelectorAll("[data-open-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetIdx = Number(btn.getAttribute("data-open-tab"));
      if (Number.isInteger(targetIdx) && targetIdx >= 0 && targetIdx < tabs.length) {
        activateTab(targetIdx);
        history.replaceState(null, "", tabHashes[targetIdx]);
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    });
  });

  if (window.location.hash === "#muutos") {
    activateTab(1);
  } else if (window.location.hash === "#liberaali-vaalikone" || window.location.hash === "#vaalikone2") {
    activateTab(2);
  } else if (window.location.hash === "#3d") {
    activateTab(3);
  } else if (window.location.hash === "#identiteetti") {
    activateTab(4);
  } else if (window.location.hash === "#menetelmat" || window.location.hash === "#data") {
    activateTab(5);
  }

  window.addEventListener("open-candidate-2d", (ev) => {
    const cid = Number(ev?.detail?.candidateId);
    if (!cid || !state.data) return;
    const cand = state.data.candidates.find((c) => c.id === cid);
    if (!cand) return;
    state.selectedParties.add(cand.party);
    state.selectedCandidateId = cid;
    renderPartyPills();
    activateTab(0);
    history.replaceState(null, "", "#nelikentta");
    renderAll();
    document.getElementById("inspector-heading")?.scrollIntoView({ behavior: "smooth", block: "start" });
  });
}

async function init() {
  bindControls();
  try {
    const resp = await fetch("/data.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    state.data = await resp.json();
    state.selectedParties = new Set(state.data.meta.default_parties);
    const initial = getFilteredCandidates();
    if (initial.length > 0) {
      const featured = initial.find((c) => c.id === 2027001);
      const best = featured || [...initial].sort((a, b) => b.expl_count - a.expl_count)[0];
      state.selectedCandidateId = best.id;
    }
    renderPartyPills();
    renderAll();
  } catch (err) {
    els.compassPlot.textContent = `Virhe ladattaessa aineistoa: ${err.message}`;
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
