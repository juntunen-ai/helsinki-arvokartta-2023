/**
 * 3D Arvokuutio (4D) – Interaktiivinen moniulotteinen vaalikoneanalyysi (Plotly.js WebGL 3D).
 *
 * Ominaisuudet:
 * - Multi-Projection Switcher:
 *   1) 4D Eksplisiittinen 3D-kuutio (Talous, Arvot & Kulttuuri, Kansainvälisyys/Suvereniteetti, Kaupunki/Maaseutu)
 *   2) 3D PCA -klusterikartta (30 raakakysymystä)
 *   3) 3D Tekstiupotus (avoimet perustelut, TF-IDF + SVD)
 * - Snap-to-Plane -kamerapainikkeet (Isometrinen 3D, X×Y, X×Z, Y×Z)
 * - Läpikuultavat puolueiden 3D-kuoret (mesh3d convex hulls) ja 4D-koheesiomittarit
 * - Aito 30-ulotteinen lähinaapurihaku (kosinisamankaltaisuus + piilotetut puoluerajat ylittävät naapurit)
 * - 4-ulotteinen tutkakuvio (scatterpolar) ehdokkaan ja puolueen keskiarvon vertailuun
 */

const DIM_ORDER = ["econ", "cultural", "globalism", "urban_rural", "ecology"];

const CAMERA_PRESETS = {
  iso: { eye: { x: 1.55, y: 1.55, z: 1.25 }, up: { x: 0, y: 0, z: 1 } },
  xy: { eye: { x: 0.001, y: -0.001, z: 2.35 }, up: { x: 0, y: 1, z: 0 } },
  xz: { eye: { x: 0.001, y: -2.35, z: 0.001 }, up: { x: 0, y: 0, z: 1 } },
  yz: { eye: { x: 2.35, y: 0.001, z: 0.001 }, up: { x: 0, y: 0, z: 1 } },
};

const state3d = {
  loaded: false,
  data: null,
  byId: new Map(),
  partyStatsByParty: new Map(),
  projection: "explicit", // "explicit" | "pca" | "text"
  axisX: "econ",
  axisY: "cultural",
  axisZ: "globalism",
  colorMode: "party", // "party" | "econ" | "cultural" | "globalism" | "urban_rural" | "ecology"
  showHulls: true,
  showCentroids: true,
  selectedParties: new Set(),
  selectedCandidateId: null,
  searchQuery: "",
  activeCamera: "iso",
};

function fmtSigned(val) {
  const n = Number(val);
  const absFixed = Math.abs(n).toFixed(2);
  if (absFixed === "0.00") return "+0.00";
  return (n >= 0 ? "+" : "-") + absFixed;
}

function getUnused4thDim() {
  const used = new Set([state3d.axisX, state3d.axisY, state3d.axisZ]);
  return DIM_ORDER.find((d) => !used.has(d)) || "urban_rural";
}

function getFilteredCandidates() {
  if (!state3d.data) return [];
  const q = state3d.searchQuery.trim().toLowerCase();
  return state3d.data.candidates.filter((c) => {
    if (!state3d.selectedParties.has(c.party)) return false;
    if (state3d.projection === "text" && !c.text3d) return false;
    if (q) {
      const hay = `${c.name} ${c.party} ${c.party_name} ${c.style}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

function getPointCoords(c) {
  if (state3d.projection === "pca") {
    return { x: c.pca3d[0], y: c.pca3d[1], z: c.pca3d[2] };
  }
  if (state3d.projection === "text") {
    const t = c.text3d || [0, 0, 0];
    return { x: t[0], y: t[1], z: t[2] };
  }
  return {
    x: c.dims[state3d.axisX],
    y: c.dims[state3d.axisY],
    z: c.dims[state3d.axisZ],
  };
}

const COMPACT_AXIS_TITLES = {
  econ: "Talous (-1 Vas · +1 Oik)",
  cultural: "Kulttuuri (-1 Per · +1 Prog)",
  globalism: "Globalismi (-1 Nat · +1 Glob)",
  urban_rural: "Kaupunki/Maaseutu (-1 Maa · +1 Urb)",
  ecology: "Ekologia (-1 Kasvu · +1 Eko)",
};

function getAxisTitles() {
  if (state3d.projection === "pca") {
    const v = state3d.data.meta.pca_variance_explained || [0, 0, 0];
    return {
      x: `PC1 (${(v[0] * 100).toFixed(1)} %)`,
      y: `PC2 (${(v[1] * 100).toFixed(1)} %)`,
      z: `PC3 (${(v[2] * 100).toFixed(1)} %)`,
    };
  }
  if (state3d.projection === "text") {
    const v = state3d.data.meta.text_variance_explained || [0, 0, 0];
    return {
      x: `Retoriikka 1 (${(v[0] * 100).toFixed(1)} %)`,
      y: `Retoriikka 2 (${(v[1] * 100).toFixed(1)} %)`,
      z: `Retoriikka 3 (${(v[2] * 100).toFixed(1)} %)`,
    };
  }
  return {
    x: COMPACT_AXIS_TITLES[state3d.axisX] || state3d.axisX,
    y: COMPACT_AXIS_TITLES[state3d.axisY] || state3d.axisY,
    z: COMPACT_AXIS_TITLES[state3d.axisZ] || state3d.axisZ,
  };
}

function renderPartyPills3D() {
  const wrap = document.getElementById("d3-party-pills");
  if (!wrap || !state3d.data) return;
  wrap.replaceChildren();

  for (const party of state3d.data.meta.ordered_parties) {
    const stat = state3d.partyStatsByParty.get(party);
    const color = stat?.color || "#6E6E6E";
    const btn = document.createElement("button");
    btn.type = "button";
    const active = state3d.selectedParties.has(party);
    btn.className = `party-pill${active ? " active" : ""}`;
    btn.setAttribute("aria-pressed", String(active));

    const dot = document.createElement("span");
    dot.className = "party-pill-dot";
    dot.style.backgroundColor = color;

    const label = document.createElement("span");
    label.textContent = party;

    btn.append(dot, label);
    btn.addEventListener("click", () => {
      if (state3d.selectedParties.has(party)) state3d.selectedParties.delete(party);
      else state3d.selectedParties.add(party);
      renderPartyPills3D();
      renderAll3D();
    });
    wrap.appendChild(btn);
  }
}

function renderKpis3D(filtered) {
  const countEl = document.getElementById("d3-kpi-count");
  const countSub = document.getElementById("d3-kpi-count-sub");
  const tightEl = document.getElementById("d3-kpi-tight");
  const tightSub = document.getElementById("d3-kpi-tight-sub");
  const wideEl = document.getElementById("d3-kpi-wide");
  const wideSub = document.getElementById("d3-kpi-wide-sub");
  const crossEl = document.getElementById("d3-kpi-cross");
  const crossSub = document.getElementById("d3-kpi-cross-sub");

  if (countEl) countEl.textContent = `${filtered.length} / ${state3d.data.meta.total_candidates}`;
  if (countSub) {
    const modeLabel =
      state3d.projection === "explicit"
        ? "5D eksplisiittinen arvokuutio"
        : state3d.projection === "pca"
          ? `PCA 3D (${(state3d.data.meta.pca_variance_explained.reduce((a, b) => a + b, 0) * 100).toFixed(1)} % selitysaste)`
          : `Tekstiupotus (${state3d.data.meta.text_embedded_candidates} perustelutekstiä)`;
    countSub.textContent = modeLabel;
  }

  const eligibleStats = state3d.data.party_stats.filter(
    (ps) => state3d.selectedParties.has(ps.party) && ps.n >= 5
  );
  if (eligibleStats.length > 0) {
    const sorted = [...eligibleStats].sort((a, b) => (a.spread_5d ?? a.spread_4d) - (b.spread_5d ?? b.spread_4d));
    const tight = sorted[0];
    const wide = sorted[sorted.length - 1];
    if (tightEl) tightEl.textContent = `${tight.party} (${(tight.spread_5d ?? tight.spread_4d).toFixed(2)})`;
    if (tightSub) tightSub.textContent = `Tiivein sisäinen linja (n=${tight.n})`;
    if (wideEl) wideEl.textContent = `${wide.party} (${(wide.spread_5d ?? wide.spread_4d).toFixed(2)})`;
    if (wideSub) wideSub.textContent = `Suurin sisäinen hajonta (n=${wide.n})`;
  } else {
    if (tightEl) tightEl.textContent = "–";
    if (tightSub) tightSub.textContent = "Valitse puolueita (n ≥ 5)";
    if (wideEl) wideEl.textContent = "–";
    if (wideSub) wideSub.textContent = "";
  }

  const selected = state3d.byId.get(state3d.selectedCandidateId);
  if (selected) {
    if (crossEl) crossEl.textContent = `${selected.name} (${selected.party})`;
    if (selected.nn_cross?.length > 0) {
      const [topCrossId, simPct] = selected.nn_cross[0];
      const neighbor = state3d.byId.get(topCrossId);
      if (crossSub) {
        crossSub.textContent = neighbor
          ? `Lähin ristikkäisnaapuri (30D): ${neighbor.name} (${neighbor.party}) · ${simPct.toFixed(1)} %`
          : "";
      }
    } else if (crossSub) {
      crossSub.textContent = "Klikkaa pistettä 3D-kuutiossa vaihtaaksesi";
    }
  } else {
    if (crossEl) crossEl.textContent = "–";
    if (crossSub) crossSub.textContent = "Klikkaa pistettä 3D-kuutiossa";
  }
}

function renderCube3D(filtered) {
  const plotEl = document.getElementById("d3-cube-plot");
  if (!plotEl || !window.Plotly) return;
  plotEl.querySelector(".loading-placeholder")?.remove();

  const traces = [];
  const titles = getAxisTitles();
  const useDimColor = state3d.projection === "explicit" && state3d.colorMode !== "party" && Boolean(state3d.data.dimensions[state3d.colorMode]);
  const colorDimKey = useDimColor ? state3d.colorMode : getUnused4thDim();
  const colorDimMeta = state3d.data.dimensions[colorDimKey];

  // 1. Läpikuultavat 3D-puoluekuoret (mesh3d convex hulls)
  if (state3d.showHulls && !useDimColor) {
    const byParty = new Map();
    for (const c of filtered) {
      if (!byParty.has(c.party)) byParty.set(c.party, []);
      byParty.get(c.party).push(c);
    }
    for (const party of state3d.data.meta.ordered_parties) {
      const grp = byParty.get(party);
      if (!grp || grp.length < 4) continue;
      const pts = grp.map(getPointCoords);
      traces.push({
        type: "mesh3d",
        x: pts.map((p) => p.x),
        y: pts.map((p) => p.y),
        z: pts.map((p) => p.z),
        alphahull: 0,
        opacity: 0.14,
        color: grp[0].color,
        name: `${party} (3D-kuori)`,
        legendgroup: party,
        showlegend: false,
        hoverinfo: "skip",
        flatshading: true,
      });
    }
  }

  // 2. Ehdokaspisteet (joko puolueväreillä tai valitun ulottuvuuden jatkuvalla väriasteikolla)
  if (useDimColor) {
    const pts = filtered.map(getPointCoords);
    traces.push({
      type: "scatter3d",
      mode: "markers",
      name: `Väri: ${colorDimMeta.short}`,
      x: pts.map((p) => p.x),
      y: pts.map((p) => p.y),
      z: pts.map((p) => p.z),
      customdata: filtered.map((c) => c.id),
      text: filtered.map(
        (c) =>
          `<b>${c.name}</b> (${c.party})<br>` +
          `Talous: ${fmtSigned(c.dims.econ)} · Kulttuuri: ${fmtSigned(c.dims.cultural)}<br>` +
          `Globalismi: ${fmtSigned(c.dims.globalism)} · Kaupunki: ${fmtSigned(c.dims.urban_rural)} · Ekologia: ${fmtSigned(c.dims.ecology)}`
      ),
      hovertemplate: "%{text}<extra></extra>",
      marker: {
        size: 6,
        color: filtered.map((c) => c.dims[colorDimKey]),
        cmin: -1,
        cmax: 1,
        colorscale: [
          [0.0, "#000000"],
          [0.5, "#A6A6A6"],
          [1.0, "#F9B000"],
        ],
        colorbar: {
          title: { text: `${colorDimMeta.short}<br>(-1 ↔ +1)`, font: { size: 11, color: "#000000" } },
          thickness: 14,
          len: 0.65,
          tickfont: { size: 10, color: "#4D4D4D" },
        },
        line: { width: 0.8, color: "#FFFFFF" },
      },
    });
  } else {
    const byParty = new Map();
    for (const c of filtered) {
      if (!byParty.has(c.party)) byParty.set(c.party, []);
      byParty.get(c.party).push(c);
    }

    for (const party of state3d.data.meta.ordered_parties) {
      const grp = byParty.get(party);
      if (!grp || grp.length === 0) continue;
      const pts = grp.map(getPointCoords);
      traces.push({
        type: "scatter3d",
        mode: "markers",
        name: `${party} (${grp.length})`,
        legendgroup: party,
        x: pts.map((p) => p.x),
        y: pts.map((p) => p.y),
        z: pts.map((p) => p.z),
        customdata: grp.map((c) => c.id),
        text: grp.map(
          (c) =>
            `<b>${c.name}</b> (${c.party})<br>` +
            `Talous: ${fmtSigned(c.dims.econ)} · Kulttuuri: ${fmtSigned(c.dims.cultural)}<br>` +
            `Globalismi: ${fmtSigned(c.dims.globalism)} · Kaupunki: ${fmtSigned(c.dims.urban_rural)} · Ekologia: ${fmtSigned(c.dims.ecology)}`
        ),
        hovertemplate: "%{text}<extra></extra>",
        marker: {
          size: 5.8,
          color: grp[0].color,
          opacity: 0.88,
          line: { width: 0.6, color: "#FFFFFF" },
        },
      });

      // Puolueen 3D-keskipiste (timantti)
      if (state3d.showCentroids && grp.length >= 2) {
        const mx = pts.reduce((a, p) => a + p.x, 0) / pts.length;
        const my = pts.reduce((a, p) => a + p.y, 0) / pts.length;
        const mz = pts.reduce((a, p) => a + p.z, 0) / pts.length;
        traces.push({
          type: "scatter3d",
          mode: "markers+text",
          name: `${party} keskipiste`,
          legendgroup: party,
          showlegend: false,
          x: [mx],
          y: [my],
          z: [mz],
          text: [party],
          textposition: "top center",
          textfont: { size: 11, color: "#000000", family: "Raleway, Arial, sans-serif" },
          marker: {
            size: 8.5,
            symbol: "diamond",
            color: grp[0].color,
            line: { width: 2, color: "#000000" },
          },
          hovertemplate: `<b>${party} keskipiste</b> (n=${grp.length})<br>X=%{x:+.2f}, Y=%{y:+.2f}, Z=%{z:+.2f}<extra></extra>`,
        });
      }
    }
  }

  // 3. Valitun ehdokkaan korostus + 30D-ristikkäisnaapureiden linkkiviivat 3D-avaruudessa
  const selected = filtered.find((c) => c.id === state3d.selectedCandidateId);
  if (selected) {
    const sp = getPointCoords(selected);
    traces.push({
      type: "scatter3d",
      mode: "markers+text",
      name: `Valittu: ${selected.name}`,
      x: [sp.x],
      y: [sp.y],
      z: [sp.z],
      customdata: [selected.id],
      text: [selected.name],
      textposition: "top center",
      textfont: { size: 12, color: "#000000", family: "Raleway, Arial, sans-serif" },
      marker: {
        size: 11,
        symbol: "diamond",
        color: "#F9B000",
        line: { width: 2.5, color: "#000000" },
      },
      hovertemplate: `<b>VALITTU: ${selected.name}</b> (${selected.party})<br>X=%{x:+.2f}, Y=%{y:+.2f}, Z=%{z:+.2f}<extra></extra>`,
    });

    // Piirretään katkoviivat valitusta ehdokkaasta hänen 3 lähimpään ristikkäisnaapuriinsa (jos näkyvissä)
    const lx = [], ly = [], lz = [];
    for (const [nid] of selected.nn_cross || []) {
      const nb = filtered.find((c) => c.id === nid);
      if (!nb) continue;
      const np = getPointCoords(nb);
      lx.push(sp.x, np.x, null);
      ly.push(sp.y, np.y, null);
      lz.push(sp.z, np.z, null);
    }
    if (lx.length > 0) {
      traces.push({
        type: "scatter3d",
        mode: "lines",
        name: "30D ristikkäisnaapurit",
        x: lx,
        y: ly,
        z: lz,
        line: { color: "#000000", width: 3, dash: "dot" },
        hoverinfo: "skip",
      });
    }
  }

  const axisStyle = (titleText) => ({
    title: { text: titleText, font: { size: 11, color: "#000000", family: "Raleway, Arial, sans-serif" } },
    range: [-1.08, 1.08],
    dtick: 0.5,
    backgroundcolor: "#F5F5F5",
    showbackground: true,
    gridcolor: "#D2D2D2",
    zerolinecolor: "#A6A6A6",
    zerolinewidth: 2,
    tickfont: { size: 10, color: "#4D4D4D" },
  });

  const layout = {
    height: 660,
    margin: { l: 0, r: 0, t: 10, b: 10 },
    font: { family: "Raleway, Arial, sans-serif", color: "#4D4D4D" },
    paper_bgcolor: "#FFFFFF",
    scene: {
      aspectmode: "cube",
      xaxis: axisStyle(titles.x),
      yaxis: axisStyle(titles.y),
      zaxis: axisStyle(titles.z),
      camera: CAMERA_PRESETS[state3d.activeCamera] || CAMERA_PRESETS.iso,
    },
    legend: {
      orientation: "h",
      y: -0.04,
      x: 0.5,
      xanchor: "center",
      font: { size: 11, color: "#4D4D4D" },
    },
    uirevision: `${state3d.projection}-${state3d.axisX}-${state3d.axisY}-${state3d.axisZ}-${state3d.activeCamera}`,
  };

  window.Plotly.react(plotEl, traces, layout, { responsive: true, displaylogo: false });

  if (!plotEl.__bound3dClick) {
    plotEl.__bound3dClick = true;
    plotEl.on("plotly_click", (ev) => {
      const points = ev?.points || [];
      let pickedId = null;
      for (const pt of points) {
        if (pt?.data?.type !== "scatter3d") continue;
        const fromPt = Array.isArray(pt.customdata) ? pt.customdata[0] : pt.customdata;
        const fromData =
          Array.isArray(pt.data.customdata) && pt.pointNumber != null
            ? pt.data.customdata[pt.pointNumber]
            : null;
        const rawCid = fromPt ?? fromData;
        if (rawCid != null && state3d.byId.has(Number(rawCid))) {
          pickedId = Number(rawCid);
          // Suositaan muuta kuin jo korostettua timanttia jos käyttäjä klikkasi viereistä pistettä
          if (pickedId !== state3d.selectedCandidateId) break;
        }
      }
      if (pickedId != null) {
        state3d.selectedCandidateId = pickedId;
        renderAll3D();
      }
    });
  }
}

function renderCandidateSelect3D(filtered) {
  const sel = document.getElementById("d3-candidate-select");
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

  if (!sorted.some((c) => c.id === state3d.selectedCandidateId)) {
    const featured = sorted.find((c) => c.id === 2027001);
    state3d.selectedCandidateId = featured ? featured.id : sorted[0].id;
  }

  for (const c of sorted) {
    const opt = document.createElement("option");
    opt.value = String(c.id);
    opt.textContent = `${c.name} (${c.party})`;
    opt.selected = c.id === state3d.selectedCandidateId;
    sel.appendChild(opt);
  }
}

function renderInspector3D() {
  const c = state3d.byId.get(state3d.selectedCandidateId);
  const nameEl = document.getElementById("d3-insp-name");
  const metaEl = document.getElementById("d3-insp-meta");
  const scoresEl = document.getElementById("d3-insp-scores");
  const summaryEl = document.getElementById("d3-insp-summary");
  const open2dBtn = document.getElementById("d3-open-2d-btn");
  const crossWrap = document.getElementById("d3-nn-cross");
  const allWrap = document.getElementById("d3-nn-all");
  const farWrap = document.getElementById("d3-nn-far");
  const radarEl = document.getElementById("d3-radar-plot");

  if (!c) {
    if (nameEl) nameEl.textContent = "Valitse ehdokas 3D-kuutiosta";
    if (metaEl) metaEl.textContent = "";
    if (summaryEl) summaryEl.hidden = true;
    if (open2dBtn) open2dBtn.disabled = true;
    return;
  }

  const partyStat = state3d.partyStatsByParty.get(c.party);
  if (nameEl) nameEl.textContent = `${c.name} (${c.party_name})`;
  if (metaEl) {
    metaEl.textContent = `${c.style || "Ehdokasprofiili"} · 2D-sijainti: X=${fmtSigned(c.x_2d)}, Y=${fmtSigned(c.y_2d)}${partyStat ? ` · Puolueen 4D-hajonta: ${partyStat.spread_4d.toFixed(2)}` : ""}`;
  }
  if (summaryEl) {
    if (c.summary) {
      summaryEl.hidden = false;
      summaryEl.textContent = c.summary;
    } else {
      summaryEl.hidden = true;
      summaryEl.textContent = "";
    }
  }
  if (open2dBtn) {
    open2dBtn.disabled = false;
    open2dBtn.textContent = `Avaa ehdokkaan ${c.name} täysi profiili ja perustelut →`;
  }

  // 4D score pills
  if (scoresEl) {
    scoresEl.replaceChildren();
    for (const key of DIM_ORDER) {
      const m = state3d.data.dimensions[key];
      const val = c.dims[key];
      const pill = document.createElement("div");
      pill.className = "d3-dim-card";

      const lbl = document.createElement("div");
      lbl.className = "d3-dim-label";
      lbl.textContent = m.short;

      const num = document.createElement("div");
      num.className = "d3-dim-value";
      num.textContent = fmtSigned(val);

      const pole = document.createElement("div");
      pole.className = "d3-dim-pole";
      pole.textContent = val < -0.15 ? m.neg_label.split(" (")[0] : val > 0.15 ? m.pos_label.split(" (")[0] : "Keskellä";

      pill.append(lbl, num, pole);
      scoresEl.appendChild(pill);
    }
  }

  // 5-Axis Radar Chart (scatterpolar) vs Party Mean
  if (radarEl && window.Plotly) {
    const thetaLabels = [
      "Talous (+1 Oik)",
      "Kulttuuri (+1 Prog)",
      "Globalismi (+1 Glob)",
      "Kaupunki (+1 Urb)",
      "Ekologia (+1 Eko)",
      "Talous (+1 Oik)",
    ];
    const candR = [c.dims.econ, c.dims.cultural, c.dims.globalism, c.dims.urban_rural, c.dims.ecology, c.dims.econ];

    const radarTraces = [];
    if (partyStat) {
      radarTraces.push({
        type: "scatterpolar",
        r: [partyStat.econ, partyStat.cultural, partyStat.globalism, partyStat.urban_rural, partyStat.ecology, partyStat.econ],
        theta: thetaLabels,
        name: `${c.party} keskiarvo`,
        fill: "toself",
        fillcolor: "rgba(166, 166, 166, 0.22)",
        line: { color: "#4D4D4D", width: 2, dash: "dash" },
        marker: { size: 5, color: "#4D4D4D" },
      });
    }
    radarTraces.push({
      type: "scatterpolar",
      r: candR,
      theta: thetaLabels,
      name: c.name,
      fill: "toself",
      fillcolor: "rgba(249, 176, 0, 0.34)",
      line: { color: "#000000", width: 2.6 },
      marker: { size: 7, color: "#F9B000", line: { width: 1.5, color: "#000000" } },
    });

    window.Plotly.react(
      radarEl,
      radarTraces,
      {
        height: 330,
        margin: { l: 55, r: 55, t: 28, b: 48 },
        font: { family: "Raleway, Arial, sans-serif", color: "#4D4D4D" },
        paper_bgcolor: "#FFFFFF",
        polar: {
          bgcolor: "#F5F5F5",
          radialaxis: {
            visible: true,
            range: [-1, 1],
            dtick: 0.5,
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

  // Helper to render clickable neighbor rows
  const renderNeighborList = (container, list, variant = "normal") => {
    if (!container) return;
    container.replaceChildren();
    for (const [nid, simPct, cosVal] of list || []) {
      const nb = state3d.byId.get(nid);
      if (!nb) continue;
      const d2d = Math.hypot(nb.x_2d - c.x_2d, nb.y_2d - c.y_2d);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `d3-neighbor-btn${variant === "cross" ? " is-cross" : variant === "far" ? " is-far" : ""}`;

      const dot = document.createElement("span");
      dot.className = "v2-party-dot";
      dot.style.backgroundColor = nb.color;

      const info = document.createElement("span");
      info.className = "d3-neighbor-name";
      info.textContent = `${nb.name} (${nb.party})`;

      const badge = document.createElement("span");
      badge.className = "d3-neighbor-sim";
      badge.textContent = `${simPct.toFixed(1)} % · 2D Δ=${d2d.toFixed(2)}`;
      badge.title = `30 kysymyksen kosinisamankaltaisuus: ${cosVal.toFixed(3)} · 2D-nelikentän etäisyys: ${d2d.toFixed(2)}`;

      btn.append(dot, info, badge);
      btn.addEventListener("click", () => {
        state3d.selectedParties.add(nb.party);
        state3d.selectedCandidateId = nb.id;
        renderPartyPills3D();
        renderAll3D();
      });
      container.appendChild(btn);
    }
  };

  renderNeighborList(crossWrap, c.nn_cross, "cross");
  renderNeighborList(allWrap, c.nn_all, "normal");
  renderNeighborList(farWrap, c.nn_far, "far");
}

function renderPartyCohesionTable() {
  const tbody = document.getElementById("d3-cohesion-tbody");
  if (!tbody || !state3d.data) return;
  tbody.replaceChildren();

  for (const ps of state3d.data.party_stats) {
    if (!state3d.selectedParties.has(ps.party)) continue;
    const tr = document.createElement("tr");

    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = ps.party;
    tr.appendChild(th);

    const cells = [
      ["Puolue", ps.party_name, false],
      ["Ehdokkaita", String(ps.n), true],
      ["Talous", fmtSigned(ps.econ), true],
      ["Kulttuuri", fmtSigned(ps.cultural), true],
      ["Globalismi", fmtSigned(ps.globalism), true],
      ["Kaupunki/Maaseutu", fmtSigned(ps.urban_rural), true],
      ["Ekologia", fmtSigned(ps.ecology), true],
      ["5D-hajonta", (ps.spread_5d ?? ps.spread_4d).toFixed(3), true],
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

function updateExplicitControlsVisibility() {
  const explicitControls = document.getElementById("d3-explicit-axis-controls");
  if (explicitControls) {
    explicitControls.hidden = state3d.projection !== "explicit";
  }
}

function renderAll3D() {
  if (!state3d.loaded) return;
  updateExplicitControlsVisibility();
  const filtered = getFilteredCandidates();
  renderCandidateSelect3D(filtered);
  renderKpis3D(filtered);
  renderCube3D(filtered);
  renderInspector3D();
  renderPartyCohesionTable();
}

function bindEvents3D() {
  document.querySelectorAll('input[name="d3-projection"]').forEach((el) => {
    el.addEventListener("change", (e) => {
      state3d.projection = e.target.value;
      renderAll3D();
    });
  });

  const bindAxisSelect = (id, field) => {
    const el = document.getElementById(id);
    el?.addEventListener("change", (e) => {
      state3d[field] = e.target.value;
      renderAll3D();
    });
  };
  bindAxisSelect("d3-axis-x", "axisX");
  bindAxisSelect("d3-axis-y", "axisY");
  bindAxisSelect("d3-axis-z", "axisZ");

  document.getElementById("d3-color-select")?.addEventListener("change", (e) => {
    state3d.colorMode = e.target.value;
    renderAll3D();
  });

  document.getElementById("d3-show-hulls")?.addEventListener("change", (e) => {
    state3d.showHulls = e.target.checked;
    renderAll3D();
  });

  document.getElementById("d3-show-centroids")?.addEventListener("change", (e) => {
    state3d.showCentroids = e.target.checked;
    renderAll3D();
  });

  document.querySelectorAll("[data-d3-cam]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const camKey = btn.dataset.d3Cam;
      if (!CAMERA_PRESETS[camKey]) return;
      state3d.activeCamera = camKey;
      document.querySelectorAll("[data-d3-cam]").forEach((b) => {
        b.classList.toggle("active", b.dataset.d3Cam === camKey);
      });
      const plotEl = document.getElementById("d3-cube-plot");
      if (plotEl?.data && window.Plotly) {
        window.Plotly.relayout(plotEl, { "scene.camera": CAMERA_PRESETS[camKey] });
      }
    });
  });

  document.getElementById("d3-btn-major")?.addEventListener("click", () => {
    state3d.selectedParties = new Set(state3d.data.meta.default_parties);
    renderPartyPills3D();
    renderAll3D();
  });

  document.getElementById("d3-btn-all")?.addEventListener("click", () => {
    state3d.selectedParties = new Set(state3d.data.meta.ordered_parties);
    renderPartyPills3D();
    renderAll3D();
  });

  document.getElementById("d3-btn-clear")?.addEventListener("click", () => {
    state3d.selectedParties.clear();
    renderPartyPills3D();
    renderAll3D();
  });

  document.getElementById("d3-search-input")?.addEventListener("input", (e) => {
    state3d.searchQuery = e.target.value;
    renderAll3D();
  });

  document.getElementById("d3-candidate-select")?.addEventListener("change", (e) => {
    if (e.target.value) {
      state3d.selectedCandidateId = Number(e.target.value);
      renderAll3D();
    }
  });

  document.getElementById("d3-open-2d-btn")?.addEventListener("click", () => {
    if (state3d.selectedCandidateId == null) return;
    window.dispatchEvent(
      new CustomEvent("open-candidate-2d", {
        detail: { candidateId: state3d.selectedCandidateId },
      })
    );
  });
}

export async function ensure3DLoaded() {
  if (state3d.loaded) {
    resize3DPlots();
    return;
  }
  const plotEl = document.getElementById("d3-cube-plot");
  try {
    const resp = await fetch("/data_3d.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    state3d.data = await resp.json();
    state3d.byId = new Map(state3d.data.candidates.map((c) => [c.id, c]));
    state3d.partyStatsByParty = new Map(state3d.data.party_stats.map((ps) => [ps.party, ps]));
    state3d.selectedParties = new Set(state3d.data.meta.default_parties);
    const featured = state3d.data.candidates.find((c) => c.id === 2027001);
    state3d.selectedCandidateId = featured ? featured.id : state3d.data.candidates[0]?.id || null;

    bindEvents3D();
    renderPartyPills3D();
    state3d.loaded = true;
    renderAll3D();
  } catch (err) {
    if (plotEl) plotEl.textContent = `Virhe ladattaessa 3D-aineistoa: ${err.message}`;
  }
}

export function resize3DPlots() {
  if (!window.Plotly) return;
  for (const id of ["d3-cube-plot", "d3-radar-plot"]) {
    const el = document.getElementById(id);
    if (el && el.data) window.Plotly.Plots.resize(el);
  }
}
