/* Charts of how each method locates faults on one test feeder, shared by /monitor/, /lab/ and /model/. Input: the
   "detail" block of one feeder in window.STUDY.extensions.multi_feeder.feeders (scripts/build_study_site.py reads it
   from results/transfer/multi_feeder_benchmark.json, phase2_ieee123.json and phase3_ieee34/37.json): accuracy by
   zone, by fault type, for ground faults by resistance, and with one measuring device missing, for the FPI rule,
   GBDT and GNN. Every fault behind these numbers is an OpenDSS simulation. Nothing is computed here but the layout. */
(() => {
  "use strict";
  const M = [["fpi", "FPI"], ["gbdt", "GBDT"], ["gnn", "GNN"]];
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const pct = v => (100 * v).toFixed(1) + "%";
  /* accuracy -> colour, red (low) to amber to green (high); colour carries the value */
  const ramp = v => { const t = Math.max(0, Math.min(1, v)); const a = t < 0.5 ? [214, 69, 65] : [225, 166, 56], b = t < 0.5 ? [225, 166, 56] : [76, 175, 112], u = t < 0.5 ? t / 0.5 : (t - 0.5) / 0.5;
    return "#" + a.map((x, i) => Math.round(x + (b[i] - x) * u).toString(16).padStart(2, "0")).join(""); };
  /* grouped horizontal bars: rows [{label, v: {fpi, gbdt, gnn}}]; c: colours {fpi, gbdt, gnn, grid, text} */
  function bars(rows, c, o = {}) {
    const W = o.w || 360, LW = o.lw || 74, R = 46, bh = 5, gap = 2, rh = 3 * (bh + gap) + 8, H = 18 + rows.length * rh, x = v => LW + (W - LW - R) * v;
    let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;display:block" role="img" aria-label="${esc(o.aria || "accuracy")}"><g font-size="10.5" fill="${c.text}">`;
    [0, 0.5, 1].forEach(f => { s += `<line x1="${x(f)}" x2="${x(f)}" y1="12" y2="${H}" stroke="${c.grid}"/><text x="${x(f)}" y="9" text-anchor="middle">${100 * f}%</text>`; });
    rows.forEach((r, i) => { const y0 = 16 + i * rh;
      s += `<text x="0" y="${y0 + 1.5 * (bh + gap) + 4}">${esc(r.label)}</text>`;
      M.forEach(([k], j) => { const v = r.v[k]; if (v == null) return;
        s += `<rect x="${x(0)}" y="${y0 + j * (bh + gap)}" width="${Math.max(0, x(v) - x(0)).toFixed(1)}" height="${bh}" rx="1" fill="${c[k]}"><title>${M[j][1]}: ${pct(v)}</title></rect>`; });
      const g = r.v.gbdt; if (g != null) s += `<text x="${W}" y="${y0 + 1.5 * (bh + gap) + 4}" text-anchor="end" fill="${c.gbdt}">${pct(g)}</text>`; });
    return s + `</g></svg>`;
  }
  /* ground-fault accuracy against fault resistance (log axis), one line per method */
  function lines(det, c, o = {}) {
    const keys = Object.keys((det.gbdt || {}).slg_by_resistance || {}).sort((a, b) => +a - +b); if (!keys.length) return "";
    const W = o.w || 360, H = o.h || 150, L = 34, Rr = 10, T = 10, Bm = 24, lx = r => Math.log10(Math.max(+r, 0.01)), x0 = lx(keys[0]), x1 = lx(keys[keys.length - 1]);
    const X = r => L + (W - L - Rr) * (lx(r) - x0) / ((x1 - x0) || 1), Y = v => T + (H - T - Bm) * (1 - v);
    let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;display:block" role="img" aria-label="${esc(o.aria || "accuracy by fault resistance")}"><g font-size="10.5" fill="${c.text}">`;
    [0, 0.5, 1].forEach(f => { s += `<line x1="${L}" x2="${W - Rr}" y1="${Y(f)}" y2="${Y(f)}" stroke="${c.grid}"/><text x="${L - 4}" y="${Y(f) + 3.5}" text-anchor="end">${100 * f}%</text>`; });
    keys.forEach(r => { s += `<text x="${X(r)}" y="${H - 8}" text-anchor="middle">${+r < 1 ? r : Math.round(+r)}</text>`; });
    s += `<text x="${W - Rr}" y="${H - 0.5}" text-anchor="end">Ω</text>`;
    M.forEach(([k, n]) => { const d = (det[k] || {}).slg_by_resistance || {}, pts = keys.filter(r => d[r] != null).map(r => `${X(r).toFixed(1)},${Y(d[r]).toFixed(1)}`);
      if (pts.length) s += `<polyline points="${pts.join(" ")}" fill="none" stroke="${c[k]}" stroke-width="${k === "gbdt" ? 2.2 : 1.5}"><title>${n}</title></polyline>`
        + keys.filter(r => d[r] != null).map(r => `<circle cx="${X(r).toFixed(1)}" cy="${Y(d[r]).toFixed(1)}" r="2.2" fill="${c[k]}"><title>${n} ${r} Ω: ${pct(d[r])}</title></circle>`).join(""); });
    return s + `</g></svg>`;
  }
  const legend = (c, labels) => `<div style="display:flex;gap:12px;flex-wrap:wrap;font-size:11.5px;margin:2px 0 6px">${M.map(([k, n]) => `<span style="display:inline-flex;align-items:center;gap:5px"><i style="display:inline-block;width:10px;height:4px;border-radius:2px;background:${c[k]}"></i>${esc((labels || {})[k] || n)}</span>`).join("")}</div>`;
  const rowsOf = (det, key, order) => (order || Object.keys((det.gbdt || {})[key] || {})).map(k => ({ label: k, v: Object.fromEntries(M.map(([m]) => [m, (((det[m] || {})[key]) || {})[k]])) }));
  /* one zone: [fpi, gbdt, gnn] accuracy in that zone, and with that zone's device missing */
  const zone = (det, z) => ({ acc: Object.fromEntries(M.map(([m]) => [m, (((det[m] || {}).by_zone) || {})[z]])), miss: Object.fromEntries(M.map(([m]) => [m, (((det[m] || {}).missing_sensor_accuracy) || {})[z]])) });
  window.FeederEval = { M, ramp, bars, lines, legend, rowsOf, zone, pct };
})();
