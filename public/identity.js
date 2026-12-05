/**
 * Identiteetti vs. Argumentaatio – Monidimensionaalinen 2D-analyysimoduuli (Taso 1, 100 % toistettava).
 *
 * Ei 3D-esitystä: yhdistää neljä toisiaan tukevaa moniulotteista 2D-näkymää:
 * 1. Episteeminen 2D-matriisi (X = Premissiperustaisuus, Y = Identiteetti-/Laumaohjautuvuus, koko = perustelujen määrä, väri = puolue)
 * 2. Rinnakkaiskoordinaatisto (Parallel Coordinates, Plotly parcoords) kaikille 5 ulottuvuudelle interaktiivisella akselisuodatuksella
 * 3. Puolueiden 5D-lämpökartta (Heatmap)
 * 4. Todistepohjainen 5D-ehdokaskortti (5-akselinen tutka + suorat tekstilainaukset ja puolueen mallivastausvertailu)
 */

const ID_DIM_ORDER = [
  "premise_depth",
  "template_conformity",
  "party_lockin",
  "affective_framing",
  "absolutism",
];

const stateId = {
  loaded: false,
  data: null,
  byId: new Map(),
  partyStatsByParty: new Map(),
  selectedParties: new Set(),
  selectedArchetype: "ALL",
  onlyWithText: false,
  searchQuery: "",
  selectedCandidateId: null,
};

function getFilteredIdCandidates() {
  if (!stateId.data) return [];
  const q = stateId.searchQuery.trim().toLowerCase();
  return stateId.data.candidates.filter((c) => {
    if (!stateId.selectedParties.has(c.party)) return false;
    if (stateId.onlyWithText && !c.has_text) return false;
    if (stateId.selectedArchetype !== "ALL" && c.archetype !== stateId.selectedArchetype) return false;
    if (q) {
      const hay = `${c.name} ${c.party} ${c.party_name} ${c.archetype}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

function renderPartyPillsId() {
  const wrap = document.getElementById("id-party-pills");
  if (!wrap || !stateId.data) return;
  wrap.replaceChildren();

  for (const party of stateId.data.meta.ordered_parties) {
    const stat = stateId.partyStatsByParty.get(party);
    const btn = document.createElement("button");
    btn.type = "button";
    const active = stateId.selectedParties.has(party);
    btn.className = `party-pill${active ? " active" : ""}`;
    btn.setAttribute("aria-pressed", String(active));

    const dot = document.createElement("span");
    dot.className = "party-pill-dot";
    dot.style.backgroundColor = stat?.color || "#6E6E6E";

    const label = document.createElement("span");
    label.textContent = party;

    btn.append(dot, label);
    btn.addEventListener("click", () => {
      if (stateId.selectedParties.has(party)) stateId.selectedParties.delete(party);
      else stateId.selectedParties.add(party);
      renderPartyPillsId();
      renderAllId();
    });
    wrap.appendChild(btn);
  }
}

function renderKpisId(filtered) {
  const countEl = document.getElementById("id-kpi-count");
  const countSub = document.getElementById("id-kpi-count-sub");
  const premEl = document.getElementById("id-kpi-prem");
  const premSub = document.getElementById("id-kpi-prem-sub");
  const tmplEl = document.getElementById("id-kpi-tmpl");
  const tmplSub = document.getElementById("id-kpi-tmpl-sub");
  const selEl = document.getElementById("id-kpi-sel");
  const selSub = document.getElementById("id-kpi-sel-sub");

  if (countEl) countEl.textContent = `${filtered.length} / ${stateId.data.meta.total_candidates}`;
  const withText = filtered.filter((c) => c.has_text).length;
  if (countSub) countSub.textContent = `Perustelutekstejä: ${withText} ehdokkaalla`;

  const eligible = stateId.data.party_stats.filter((ps) => stateId.selectedParties.has(ps.party) && ps.n >= 5);
  if (eligible.length > 0) {
    const topPrem = [...eligible].sort((a, b) => b.premise_depth - a.premise_depth)[0];
    const topTmpl = [...eligible].sort((a, b) => b.template_conformity - a.template_conformity)[0];
    if (premEl) premEl.textContent = `${topPrem.party} (${topPrem.premise_depth.toFixed(1)})`;
    if (premSub) premSub.textContent = `Korkein premissisyvyys (n=${topPrem.n})`;
    if (tmplEl) tmplEl.textContent = `${topTmpl.party} (${topTmpl.template_conformity.toFixed(1)})`;
    if (tmplSub) tmplSub.textContent = `Vahvin mallivastauskopiointi (n=${topTmpl.n})`;
  } else {
    if (premEl) premEl.textContent = "–";
    if (premSub) premSub.textContent = "Valitse puolueita (n ≥ 5)";
    if (tmplEl) tmplEl.textContent = "–";
    if (tmplSub) tmplSub.textContent = "";
  }

  const sel = stateId.byId.get(stateId.selectedCandidateId);
  if (sel) {
    if (selEl) selEl.textContent = `${sel.name} (${sel.party})`;
    if (selSub) selSub.textContent = `${sel.archetype} · Premissi ${sel.rational_axis.toFixed(0)} / Lauma ${sel.identity_axis.toFixed(0)}`;
  } else {
    if (selEl) selEl.textContent = "–";
    if (selSub) selSub.textContent = "Klikkaa pistettä matriisissa";
  }
}

function renderMatrix2D(filtered) {
  const plotEl = document.getElementById("id-matrix-plot");
  if (!plotEl || !window.Plotly) return;
  plotEl.querySelector(".loading-placeholder")?.remove();

  const medX = stateId.data.meta.median_rational;
  const medY = stateId.data.meta.median_identity;

  const byParty = new Map();
  for (const c of filtered) {
    if (!byParty.has(c.party)) byParty.set(c.party, []);
    byParty.get(c.party).push(c);
  }

  const traces = [];
  for (const party of stateId.data.meta.ordered_parties) {
    const grp = byParty.get(party);
    if (!grp || grp.length === 0) continue;
    traces.push({
      type: "scatter",
      mode: "markers",
      name: `${party} (${grp.length})`,
      x: grp.map((c) => c.rational_axis),
      y: grp.map((c) => c.identity_axis),
      customdata: grp.map((c) => c.id),
      text: grp.map(
        (c) =>
          `<b>${c.name}</b> (${c.party})<br>` +
          `Arkkityyppi: ${c.archetype}<br>` +
          `Premissiperustaisuus (X): ${c.rational_axis.toFixed(1)} · Lauma/Identiteetti (Y): ${c.identity_axis.toFixed(1)}<br>` +
          `Premissit: ${c.dims.premise_depth} · Mallivastaus: ${c.dims.template_conformity} · Blokki: ${c.dims.party_lockin}<br>` +
          `Tunnekehystys: ${c.dims.affective_framing} · Mustavalkoisuus: ${c.dims.absolutism} · Perusteluja: ${c.expl_count}/30`
      ),
      hovertemplate: "%{text}<extra></extra>",
      marker: {
        size: grp.map((c) => Math.max(7, Math.min(18, 7 + (c.expl_count / 30) * 10))),
        color: grp[0].color,
        opacity: 0.82,
        line: { width: 1, color: "#FFFFFF" },
      },
    });
  }

  const sel = filtered.find((c) => c.id === stateId.selectedCandidateId);
  if (sel) {
    traces.push({
      type: "scatter",
      mode: "markers+text",
      name: `Valittu: ${sel.name}`,
      x: [sel.rational_axis],
      y: [sel.identity_axis],
      customdata: [sel.id],
      text: [sel.name],
      textposition: "top center",
      textfont: { size: 12, color: "#000000", family: "Raleway, Arial, sans-serif" },
      marker: {
        size: 19,
        symbol: "star",
        color: "#F9B000",
        line: { width: 2.2, color: "#000000" },
      },
      hovertemplate: `<b>VALITTU: ${sel.name}</b> (${sel.party})<br>${sel.archetype}<extra></extra>`,
    });
  }

  const annotations = [
    { x: 98, y: 3, text: "↘ Itsenäinen premissiajattelija<br>(Korkea premissi · Matala lauma)", xanchor: "right", yanchor: "bottom" },
    { x: 98, y: 97, text: "↗ Puolueuskollinen asiantuntija<br>(Korkea premissi · Korkea puoluekuri)", xanchor: "right", yanchor: "top" },
    { x: 2, y: 97, text: "↖ Mallivastaus- / laumavastaaja<br>(Matala premissi · Korkea lauma/kopiointi)", xanchor: "left", yanchor: "top" },
    { x: 2, y: 3, text: "↙ Tunne- / protestivastaaja<br>(Matala premissi · Matala puoluekuri)", xanchor: "left", yanchor: "bottom" },
  ].map((a) => ({
    ...a,
    showarrow: false,
    font: { size: 11, color: "#4D4D4D", family: "Raleway, Arial, sans-serif" },
    bgcolor: "rgba(255, 255, 255, 0.88)",
    bordercolor: "#D2D2D2",
    borderwidth: 1,
    borderpad: 4,
  }));

  const layout = {
    height: 580,
    margin: { l: 64, r: 24, t: 24, b: 100 },
    font: { family: "Raleway, Arial, sans-serif", color: "#4D4D4D" },
    plot_bgcolor: "#F5F5F5",
    paper_bgcolor: "#FFFFFF",
    shapes: [
      { type: "line", x0: medX, x1: medX, y0: 0, y1: 100, line: { color: "#000000", width: 1.5, dash: "dash" } },
      { type: "line", x0: 0, x1: 100, y0: medY, y1: medY, line: { color: "#000000", width: 1.5, dash: "dash" } },
    ],
    annotations,
    xaxis: {
      title: { text: "Premissi- ja argumentaatioperustaisuus (0–100) ►", font: { size: 12, color: "#000000" } },
      range: [0, 100],
      dtick: 20,
      gridcolor: "#D2D2D2",
      zeroline: false,
    },
    yaxis: {
      title: { text: "Identiteetti- ja laumaohjautuvuus (0–100) ►", font: { size: 12, color: "#000000" } },
      range: [0, 100],
      dtick: 20,
      gridcolor: "#D2D2D2",
      zeroline: false,
    },
    legend: { orientation: "h", y: -0.2, x: 0.5, xanchor: "center", font: { size: 11 } },
    hovermode: "closest",
  };

  window.Plotly.react(plotEl, traces, layout, { responsive: true, displaylogo: false });

  if (!plotEl.__boundIdClick) {
    plotEl.__boundIdClick = true;
    plotEl.on("plotly_click", (ev) => {
      const pt = ev?.points?.[0];
      const rawCid =
        pt?.customdata ??
        (Array.isArray(pt?.data?.customdata) && pt?.pointNumber != null ? pt.data.customdata[pt.pointNumber] : null);
      if (rawCid != null && stateId.byId.has(Number(rawCid))) {
        stateId.selectedCandidateId = Number(rawCid);
        renderAllId();
      }
    });
  }
}

function renderParallelCoordinates(filtered) {
  const plotEl = document.getElementById("id-parcoords-plot");
  if (!plotEl || !window.Plotly) return;
  plotEl.querySelector(".loading-placeholder")?.remove();

  if (filtered.length === 0) {
    window.Plotly.purge(plotEl);
    return;
  }

  const trace = {
    type: "parcoords",
    line: {
      color: filtered.map((c) => c.identity_axis),
      cmin: 10,
      cmax: 70,
      colorscale: [
        [0.0, "#F9B000"],
        [0.5, "#6E6E6E"],
        [1.0, "#000000"],
      ],
      showscale: true,
      colorbar: {
        title: { text: "Lauma /<br>Identiteetti", font: { size: 11, color: "#000000" } },
        thickness: 14,
        tickfont: { size: 10, color: "#4D4D4D" },
      },
    },
    dimensions: [
      { label: "Premissit (0–100)", range: [0, 100], values: filtered.map((c) => c.dims.premise_depth) },
      { label: "Mallivastaus (0–100)", range: [0, 100], values: filtered.map((c) => c.dims.template_conformity) },
      { label: "Blokkilukitus (0–100)", range: [0, 100], values: filtered.map((c) => c.dims.party_lockin) },
      { label: "Tunnekehystys (0–100)", range: [0, 100], values: filtered.map((c) => c.dims.affective_framing) },
      { label: "Mustavalkoisuus (0–100)", range: [0, 100], values: filtered.map((c) => c.dims.absolutism) },
    ],
  };

  window.Plotly.react(
    plotEl,
    [trace],
    {
      height: 410,
      margin: { l: 55, r: 75, t: 48, b: 28 },
      font: { family: "Raleway, Arial, sans-serif", color: "#000000", size: 11 },
      paper_bgcolor: "#FFFFFF",
    },
    { responsive: true, displaylogo: false }
  );
}

function renderPartyHeatmap() {
  const plotEl = document.getElementById("id-heatmap-plot");
  if (!plotEl || !window.Plotly || !stateId.data) return;
  plotEl.querySelector(".loading-placeholder")?.remove();

  const rows = stateId.data.party_stats.filter((ps) => stateId.selectedParties.has(ps.party));
  if (rows.length === 0) {
    window.Plotly.purge(plotEl);
    return;
  }

  const colLabels = ["Premissit", "Mallivastaus", "Blokkilukitus", "Tunnekehystys", "Mustavalkoisuus"];
  const yLabels = rows.map((r) => `${r.party} (n=${r.n})`);
  const zMat = rows.map((r) => [
    r.premise_depth,
    r.template_conformity,
    r.party_lockin,
    r.affective_framing,
    r.absolutism,
  ]);

  const annotations = [];
  for (let i = 0; i < rows.length; i++) {
    for (let j = 0; j < colLabels.length; j++) {
      const val = zMat[i][j];
      annotations.push({
        x: colLabels[j],
        y: yLabels[i],
        text: val.toFixed(1),
        showarrow: false,
        font: {
          size: 11,
          color: val >= 62 ? "#FFFFFF" : "#000000",
          family: "Raleway, Arial, sans-serif",
        },
      });
    }
  }

  window.Plotly.react(
    plotEl,
    [
      {
        type: "heatmap",
        x: colLabels,
        y: yLabels,
        z: zMat,
        zmin: 0,
        zmax: 100,
        colorscale: [
          [0.0, "#F5F5F5"],
          [0.38, "#FFD500"],
          [0.68, "#F9B000"],
          [1.0, "#000000"],
        ],
        hovertemplate: "<b>%{y}</b><br>%{x}: <b>%{z:.1f} / 100</b><extra></extra>",
        colorbar: {
          title: { text: "0–100", font: { size: 11, color: "#000000" } },
          thickness: 14,
          tickfont: { size: 10, color: "#4D4D4D" },
        },
      },
    ],
    {
      height: Math.max(360, rows.length * 36 + 100),
      margin: { l: 110, r: 40, t: 24, b: 54 },
      font: { family: "Raleway, Arial, sans-serif", color: "#4D4D4D" },
      paper_bgcolor: "#FFFFFF",
      plot_bgcolor: "#F5F5F5",
      annotations,
      xaxis: { side: "bottom", tickfont: { size: 11, color: "#000000" } },
      yaxis: { autorange: "reversed", tickfont: { size: 11, color: "#000000" } },
    },
    { responsive: true, displaylogo: false }
  );
}

function renderCandidateSelectId(filtered) {
  const sel = document.getElementById("id-candidate-select");
  if (!sel) return;
  const sorted = [...filtered].sort((a, b) => a.name.localeCompare(b.name, "fi"));
  sel.replaceChildren();

  if (sorted.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "Ei ehdokkaita valituilla suodattimilla";
    sel.appendChild(opt);
    return;
  }

  if (!sorted.some((c) => c.id === stateId.selectedCandidateId)) {
    const featured = sorted.find((c) => c.id === 2027001);
    stateId.selectedCandidateId = featured ? featured.id : sorted[0].id;
  }

  for (const c of sorted) {
    const opt = document.createElement("option");
    opt.value = String(c.id);
    opt.textContent = `${c.name} (${c.party}) – ${c.archetype}`;
    opt.selected = c.id === stateId.selectedCandidateId;
    sel.appendChild(opt);
  }
}

function renderInspectorId() {
  const c = stateId.byId.get(stateId.selectedCandidateId);
  const nameEl = document.getElementById("id-insp-name");
  const metaEl = document.getElementById("id-insp-meta");
  const scoresEl = document.getElementById("id-insp-scores");
  const radarEl = document.getElementById("id-radar-plot");
  const evidenceEl = document.getElementById("id-evidence-box");
  const open2dBtn = document.getElementById("id-open-2d-btn");

  if (!c) {
    if (nameEl) nameEl.textContent = "Valitse ehdokas matriisista";
    if (metaEl) metaEl.textContent = "";
    if (open2dBtn) open2dBtn.disabled = true;
    return;
  }

  const partyStat = stateId.partyStatsByParty.get(c.party);
  if (nameEl) nameEl.textContent = `${c.name} (${c.party_name})`;
  if (metaEl) {
    metaEl.textContent = `Arkkityyppi: ${c.archetype} · Premissiperustaisuus ${c.rational_axis.toFixed(1)}/100 · Lauma/Identiteetti ${c.identity_axis.toFixed(1)}/100 · Perusteluja: ${c.expl_count}/30 (${c.word_count} sanaa)`;
  }
  if (open2dBtn) {
    open2dBtn.disabled = false;
    open2dBtn.textContent = `Avaa ehdokkaan ${c.name} kaikki perustelut →`;
  }

  // 5 dark dimension cards
  if (scoresEl) {
    scoresEl.replaceChildren();
    for (const key of ID_DIM_ORDER) {
      const m = stateId.data.dimensions[key];
      const val = c.dims[key];
      const pAvg = partyStat ? partyStat[key] : null;
      const card = document.createElement("div");
      card.className = "d3-dim-card";

      const lbl = document.createElement("div");
      lbl.className = "d3-dim-label";
      lbl.textContent = m.short;

      const num = document.createElement("div");
      num.className = "d3-dim-value";
      num.textContent = `${val.toFixed(0)} / 100`;

      const sub = document.createElement("div");
      sub.className = "d3-dim-pole";
      sub.textContent = pAvg != null ? `${c.party} ka. ${pAvg.toFixed(0)}` : "";

      card.append(lbl, num, sub);
      scoresEl.appendChild(card);
    }
  }

  // 5-axis Argumentation Radar Chart
  if (radarEl && window.Plotly) {
    const theta = ["Premissit", "Mallivastaus", "Blokkilukitus", "Tunnekehystys", "Mustavalkoisuus", "Premissit"];
    const rCand = [
      c.dims.premise_depth,
      c.dims.template_conformity,
      c.dims.party_lockin,
      c.dims.affective_framing,
      c.dims.absolutism,
      c.dims.premise_depth,
    ];
    const traces = [];
    if (partyStat) {
      traces.push({
        type: "scatterpolar",
        r: [
          partyStat.premise_depth,
          partyStat.template_conformity,
          partyStat.party_lockin,
          partyStat.affective_framing,
          partyStat.absolutism,
          partyStat.premise_depth,
        ],
        theta,
        name: `${c.party} keskiarvo`,
        fill: "toself",
        fillcolor: "rgba(166, 166, 166, 0.22)",
        line: { color: "#4D4D4D", width: 2, dash: "dash" },
        marker: { size: 5, color: "#4D4D4D" },
      });
    }
    traces.push({
      type: "scatterpolar",
      r: rCand,
      theta,
      name: c.name,
      fill: "toself",
      fillcolor: "rgba(249, 176, 0, 0.34)",
      line: { color: "#000000", width: 2.6 },
      marker: { size: 7, color: "#F9B000", line: { width: 1.5, color: "#000000" } },
    });

    window.Plotly.react(
      radarEl,
      traces,
      {
        height: 340,
        margin: { l: 60, r: 60, t: 28, b: 48 },
        font: { family: "Raleway, Arial, sans-serif", color: "#4D4D4D" },
        paper_bgcolor: "#FFFFFF",
        polar: {
          bgcolor: "#F5F5F5",
          radialaxis: {
            visible: true,
            range: [0, 100],
            dtick: 25,
            gridcolor: "#D2D2D2",
            linecolor: "#A6A6A6",
            tickfont: { size: 9, color: "#6E6E6E" },
          },
          angularaxis: {
            gridcolor: "#D2D2D2",
            linecolor: "#A6A6A6",
            tickfont: { size: 11, color: "#000000" },
          },
        },
        legend: { orientation: "h", y: -0.18, x: 0.5, xanchor: "center", font: { size: 11 } },
      },
      { responsive: true, displaylogo: false }
    );
  }

  // Verifiable Evidence Quotes + Same-party Talking-Point Match
  if (evidenceEl) {
    evidenceEl.replaceChildren();
    const ev = c.evidence || {};

    const addEvidenceBlock = (titleText, bodyText, variant = "neutral", actionBtn = null) => {
      const box = document.createElement("div");
      box.className = `id-ev-box ${variant}`;
      const h = document.createElement("div");
      h.className = "id-ev-title";
      h.textContent = titleText;
      const p = document.createElement("p");
      p.className = "id-ev-text";
      p.textContent = bodyText;
      box.append(h, p);
      if (actionBtn) box.appendChild(actionBtn);
      evidenceEl.appendChild(box);
    };

    if (ev.premise_quote) {
      addEvidenceBlock(
        `Vahvin premissi- / syy–seuraus-perustelu (Kysymys #${ev.premise_quote[0]})`,
        `"${ev.premise_quote[1]}"`,
        "premise"
      );
    } else {
      addEvidenceBlock(
        "Premissiperustelut",
        "Ehdokas ei ole kirjoittanut avoimia perusteluita vaalikoneeseen.",
        "neutral"
      );
    }

    if (ev.affective_quote) {
      addEvidenceBlock(
        `Vahvin tunne- / ryhmäidentiteettikehystys (Kysymys #${ev.affective_quote[0]})`,
        `"${ev.affective_quote[1]}"`,
        "affective"
      );
    } else if (c.has_text) {
      addEvidenceBlock(
        "Tunne- ja ryhmäkehystys",
        "Perusteluista ei löytynyt voimakkaita tunne- tai me-vs-he-ryhmäilmaisuja — kieli on kauttaaltaan asiapohjaista.",
        "neutral"
      );
    }

    if (ev.template_match) {
      const tm = ev.template_match;
      const jumpBtn = document.createElement("button");
      jumpBtn.type = "button";
      jumpBtn.className = "link-btn";
      jumpBtn.textContent = `Vertaa puoluetoveriin: ${tm.other_name} →`;
      jumpBtn.addEventListener("click", () => {
        stateId.selectedCandidateId = tm.other_id;
        renderAllId();
      });
      addEvidenceBlock(
        `Lähin saman puolueen tekstiosuma (Kysymys #${tm.qid} · TF-IDF samankaltaisuus ${tm.sim_pct.toFixed(1)} %)`,
        `Oma: "${tm.my_snippet}"\n\n${tm.other_name}: "${tm.other_snippet}"`,
        tm.sim_pct >= 45 ? "template-high" : "neutral",
        jumpBtn
      );
    }
  }
}

function renderPartyTableId() {
  const tbody = document.getElementById("id-party-tbody");
  if (!tbody || !stateId.data) return;
  tbody.replaceChildren();

  for (const ps of stateId.data.party_stats) {
    if (!stateId.selectedParties.has(ps.party)) continue;
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = ps.party;
    tr.appendChild(th);

    const cells = [
      ["Puolue", ps.party_name, false],
      ["Ehdokkaita", String(ps.n), true],
      ["Premissit", ps.premise_depth.toFixed(1), true],
      ["Mallivastaus", ps.template_conformity.toFixed(1), true],
      ["Blokkilukitus", ps.party_lockin.toFixed(1), true],
      ["Tunnekehystys", ps.affective_framing.toFixed(1), true],
      ["Mustavalkoisuus", ps.absolutism.toFixed(1), true],
      ["Premissiperustaisuus (X)", ps.rational_axis.toFixed(1), true],
      ["Lauma/Identiteetti (Y)", ps.identity_axis.toFixed(1), true],
    ];
    for (const [label, val, isNum] of cells) {
      const td = document.createElement("td");
      td.dataset.label = label;
      if (isNum) td.className = "num";
      td.textContent = val;
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
}

function renderAllId() {
  if (!stateId.loaded) return;
  const filtered = getFilteredIdCandidates();
  renderCandidateSelectId(filtered);
  renderKpisId(filtered);
  renderMatrix2D(filtered);
  renderParallelCoordinates(filtered);
  renderPartyHeatmap();
  renderInspectorId();
  renderPartyTableId();
}

function bindEventsId() {
  document.getElementById("id-archetype-select")?.addEventListener("change", (e) => {
    stateId.selectedArchetype = e.target.value;
    renderAllId();
  });

  document.getElementById("id-only-text")?.addEventListener("change", (e) => {
    stateId.onlyWithText = e.target.checked;
    renderAllId();
  });

  document.getElementById("id-search-input")?.addEventListener("input", (e) => {
    stateId.searchQuery = e.target.value;
    renderAllId();
  });

  document.getElementById("id-btn-major")?.addEventListener("click", () => {
    stateId.selectedParties = new Set(stateId.data.meta.default_parties);
    renderPartyPillsId();
    renderAllId();
  });

  document.getElementById("id-btn-all")?.addEventListener("click", () => {
    stateId.selectedParties = new Set(stateId.data.meta.ordered_parties);
    renderPartyPillsId();
    renderAllId();
  });

  document.getElementById("id-btn-clear")?.addEventListener("click", () => {
    stateId.selectedParties.clear();
    renderPartyPillsId();
    renderAllId();
  });

  document.getElementById("id-candidate-select")?.addEventListener("change", (e) => {
    if (e.target.value) {
      stateId.selectedCandidateId = Number(e.target.value);
      renderAllId();
    }
  });

  document.getElementById("id-open-2d-btn")?.addEventListener("click", () => {
    if (stateId.selectedCandidateId == null) return;
    window.dispatchEvent(
      new CustomEvent("open-candidate-2d", {
        detail: { candidateId: stateId.selectedCandidateId },
      })
    );
  });
}

export async function ensureIdentityLoaded() {
  if (stateId.loaded) {
    resizeIdentityPlots();
    return;
  }
  const plotEl = document.getElementById("id-matrix-plot");
  try {
    const resp = await fetch("/data_identity.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    stateId.data = await resp.json();
    stateId.byId = new Map(stateId.data.candidates.map((c) => [c.id, c]));
    stateId.partyStatsByParty = new Map(stateId.data.party_stats.map((ps) => [ps.party, ps]));
    stateId.selectedParties = new Set(stateId.data.meta.default_parties);
    const featured = stateId.data.candidates.find((c) => c.id === 2027001);
    stateId.selectedCandidateId = featured ? featured.id : stateId.data.candidates[0]?.id || null;

    bindEventsId();
    renderPartyPillsId();
    stateId.loaded = true;
    renderAllId();
  } catch (err) {
    if (plotEl) plotEl.textContent = `Virhe ladattaessa Identiteetti vs. Argumentaatio -aineistoa: ${err.message}`;
  }
}

export function resizeIdentityPlots() {
  if (!window.Plotly) return;
  for (const id of ["id-matrix-plot", "id-parcoords-plot", "id-heatmap-plot", "id-radar-plot"]) {
    const el = document.getElementById(id);
    if (el && el.data) window.Plotly.Plots.resize(el);
  }
}
