/* Per-zone counts of a test feeder, computed one way and shared by /monitor/ and /lab/ (AGENTS rule 8: one
   computation, every page reads it). Inputs: one feeder of ../study/feeder_maps.json (m) and its entry of
   ../study/feeder_details.json (dt), both copied from results/feeders/ by scripts/build_study_site.py.
   zi is a zone index into m.zones; null or undefined means the whole feeder. */
(() => {
  "use strict";
  const inZone = (m, i, zi) => m.edges[i] && (zi == null || m.edges[i][2] === zi);
  const busInZone = (m, b, zi) => m.buses[b] && (zi == null || m.buses[b][3] === zi);
  /* device count of kind ch (S switch, R regulator, T transformer) on drawn edges */
  const kindCount = (dt, ch, zi, m) => { const s = dt.edge_kind || ""; let n = 0; for (let i = 0; i < s.length; i++) if (s[i] === ch && (zi == null || m.edges[i][2] === zi)) n++; return n; };
  const zoneStats = (m, dt, zi) => ({
    loads: (dt.loads || []).filter(l => busInZone(m, l[0], zi)),
    caps: (dt.caps || []).filter(c => busInZone(m, c[0], zi)),
    S: kindCount(dt, "S", zi, m), R: kindCount(dt, "R", zi, m), T: kindCount(dt, "T", zi, m),
  });
  /* drawn sections with 1, 2 and 3 phases */
  const phaseCounts = (m, dt, zi) => [1, 2, 3].map(n => (dt.edge_phases || []).filter((v, i) => v === n && inZone(m, i, zi)).length);
  /* underground cable sections (line code ug_...; see scripts/export_feeder_details.py) */
  const ugCount = (m, dt, zi) => (dt.ug_edges || []).filter(k => inZone(m, k, zi)).length;
  const zonePath = (m, z) => { const path = []; let p = z; while (p) { path.unshift(p.name); p = m.zones.find(x => x.name === p.parent); } return path; };
  const childZones = (m, z) => m.zones.filter(x => x.parent === z.name).map(x => x.name);
  const topLoads = (loads, n) => loads.slice().sort((a, c) => c[1] - a[1]).slice(0, n);
  window.FeederStats = { kindCount, zoneStats, phaseCounts, ugCount, zonePath, childZones, topLoads };
})();
