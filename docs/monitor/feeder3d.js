/* Monitor 3D view of any test feeder (three.js r128), in the digital-twin style of the Feeder lab
   (skill digital-twin-ui), scaled for feeders up to several thousand lines:
   - the conductors of each zone are merged into one mesh (one draw call per zone, recoloured by state);
   - poles, buildings, windows, switches, regulators, transformers and capacitors are InstancedMesh.
   Input: one feeder from ../study/feeder_maps.json and its entry in ../study/feeder_details.json
   (both written from results/feeders/ by scripts/export_feeder_maps.py and export_feeder_details.py).
   The town (buildings beside load points, streets, hills, trees, birds, stars) is illustration: the test
   feeders have no real location. Only the line layout, phases, device kinds, load kW and zones are data.
   Objects come from the Autodesk Fusion kit (mech/fusion/world_assets.py -> ../models/world/*.stl): poles by phase
   count (tap pole where 3+ lines meet, dead-end pole with its guy at a line end), one building per load point
   (kind from its kW band, set back from the nearest line, kept off roads and off each other by an occupancy grid),
   trees, birds, street lights, cars, the substation fence and gantry; devices use the SolidWorks GLBs
   (../models/*.glb) when there are few of a kind, simple shapes when there are hundreds. Without the kit the
   engine falls back to simple shapes. */
(function () {
  "use strict";
  const LIBS = [
    "https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js",
    "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js",
    "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/utils/BufferGeometryUtils.js",
    "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/STLLoader.js",
    "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/GLTFLoader.js",
    "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/shaders/CopyShader.js",
    "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/shaders/LuminosityHighPassShader.js",
    "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/postprocessing/EffectComposer.js",
    "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/postprocessing/RenderPass.js",
    "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/postprocessing/ShaderPass.js",
    "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/postprocessing/UnrealBloomPass.js",
  ];
  const loadJs = src => new Promise((res, rej) => { const s = document.createElement("script"); s.src = src; s.onload = res; s.onerror = rej; document.head.appendChild(s); });
  let libsP = null;
  const loadAll = () => libsP || (libsP = (async () => { for (const u of LIBS) await loadJs(u); })());
  /* the Fusion object kit and the SolidWorks devices, loaded once and shared by every scene (never disposed) */
  let kitP = null;
  const loadKit = () => kitP || (kitP = (async () => {
    const T = THREE, man = await fetch("../models/world/manifest.json").then(r => { if (!r.ok) throw new Error("manifest " + r.status); return r.json(); });
    const stl = new T.STLLoader(), parts = {};
    await Promise.all(Object.entries(man.parts).map(async ([name, pt]) => {
      parts[name] = {};
      await Promise.all(Object.entries(pt.roles).map(async ([role, f]) => {
        const g = await new Promise((res, rej) => stl.load("../models/world/" + f, res, undefined, rej));
        g.scale(0.001, 0.001, 0.001); g.rotateX(-Math.PI / 2); g.computeVertexNormals(); g.userData.kit = true;   // Fusion mm, z up -> metres, y up
        parts[name][role] = g;
      }));
    }));
    const glbs = {}, gl = new T.GLTFLoader();
    await Promise.all(["substation", "transformer", "auto_switch", "regulator", "capacitor"].map(n => new Promise(res =>
      gl.load(`../models/${n}.glb`, g => { g.scene.traverse(o => { if (o.geometry) o.geometry.userData.kit = true; }); glbs[n] = g.scene; res(); }, undefined, () => res()))));
    return { man, parts, glbs };
  })().catch(e => { kitP = null; throw e; }));

  const THEMES = {
    night: { bg: 0x07080a, fog: [0x07080a, 2600, 7600], ground: 0x0e1013, street: 0x17191d, hill: [0x101215, 0x1a1d22, 0x262a31],
      wall: 0x2b2d33, roof: 0x1f2126, winOn: 0xffcf72, winOff: 0x121316, wood: 0x3a3029, leaf: 0x18261c, trunk: 0x2a2018,
      map: { land: "#0c0e11", grid: "rgba(255,255,255,0.045)", casing: "#1b1e23", road: "#262a31", label: "#9aa0a8", dist: 0.13 },
      amb: 0.35, sun: 0.35, sunCol: 0x8fa6ff, bloom: [1.0, 0.55, 0.12], stars: true, wireMix: 0.45, bird: 0x9aa0a8, mark: 0xecebe6, grid: 0.035,
      pal: { live: 0xcfd6e6, bad: 0xff6a5a, ok: 0x5cc28a, warn: 0xe7b04f, accent: 0x8fb3ee, dark: 0x2a2b2f, iso: 0xe7b04f, tie: 0x5cc28a, sw: 0xecebe6, reg: 0x8fb3ee, xf: 0x9a8f7a, cap: 0x7fc4c9 } },
    day: { bg: 0xcfdfe9, fog: [0xd9e5ec, 3200, 9000], ground: 0x7f8a6c, street: 0x6c6f6d, hill: [0x667a52, 0x56664a, 0xc9ced3],
      wall: 0xe3ddd2, roof: 0xa55a43, winOn: 0x6f8aa3, winOff: 0x2f3338, wood: 0x6b4f37, leaf: 0x4f7a3c, trunk: 0x5a4330,
      map: { land: "#d9dccf", grid: "rgba(40,50,60,0.08)", casing: "#a7aba1", road: "#f7f6f1", label: "#3a4047", dist: 0.2 },
      amb: 0.6, sun: 0.85, sunCol: 0xfff3dd, bloom: null, stars: false, wireMix: 0.0, bird: 0x2a2c30, mark: 0x1f4e9c, grid: 0.08,
      pal: { live: 0x2b3036, bad: 0xc0392b, ok: 0x2c7a4b, warn: 0xb7791f, accent: 0x1f4e9c, dark: 0xb9b6ad, iso: 0xb7791f, tie: 0x2c7a4b, sw: 0x1c1c1a, reg: 0x1f4e9c, xf: 0x6b5d45, cap: 0x2f7d84 } },
    blueprint: { bg: 0x071325, fog: [0x071325, 2600, 7600], ground: 0x0a1d38, street: 0x0f2a4f, hill: [0x0c2344, 0x103059, 0x1a4a85],
      wall: 0x0f2b52, roof: 0x123566, winOn: 0x9fd2ff, winOff: 0x0b1f3a, wood: 0x2a5d9c, leaf: 0x113a5c, trunk: 0x1a3d66,
      map: { land: "#0a1c36", grid: "rgba(111,176,255,0.12)", casing: "#123866", road: "#1b4c85", label: "#9fd2ff", dist: 0.14 },
      amb: 0.6, sun: 0.4, sunCol: 0x9fc6ff, bloom: [0.9, 0.5, 0.15], stars: false, wireMix: 0.0, bird: 0x9fd2ff, mark: 0xd6ecff, grid: 0.06, edges: 0x6fb0ff,
      pal: { live: 0xd6ecff, bad: 0xff6a5a, ok: 0x5cf2b0, warn: 0xffd166, accent: 0x9fd2ff, dark: 0x16345e, iso: 0xffd166, tie: 0x5cf2b0, sw: 0xd6ecff, reg: 0x9fd2ff, xf: 0x6f9fd8, cap: 0x5cf2b0 } },
  };
  const rng = seed => () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  function noise2(seed) {
    const r = rng(seed), P = new Float32Array(512); for (let i = 0; i < 512; i++) P[i] = r();
    const h = (x, y) => P[((x * 73856093) ^ (y * 19349663)) & 511], s = t => t * t * (3 - 2 * t);
    return (x, y) => { const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi;
      const a = h(xi, yi), b = h(xi + 1, yi), c = h(xi, yi + 1), d = h(xi + 1, yi + 1), u = s(xf), v = s(yf);
      return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v; };
  }

  async function create(container, opt) {
    await loadAll();
    const kit = await loadKit().catch(e => { console.warn("feeder3d: world kit did not load, using simple shapes", e); return null; });
    const T = THREE, F = opt.feeder, DT = opt.details || {}, th = THEMES[opt.theme] || THEMES.night, PAL = th.pal, reduce = !!opt.reduceMotion;
    const B = F.buses, E = F.edges, Z = F.zones;
    const big = E.length > 1500;
    const lite = big && !!opt.lite;    // opt.lite: the old reduced set for big feeders (no span poles, wood-only poles, no town trees,
                                       // lights, cars, bloom or shadows, simple devices past 150), kept to measure against

    /* plan -> world: centre and fit into ~2,200 units */
    const xs = B.map(b => b[1]), ys = B.map(b => b[2]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const K = 2200 / (Math.max(x1 - x0, y1 - y0) || 1), cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    const W = i => new T.Vector3((B[i][1] - cx) * K, 0, -(B[i][2] - cy) * K);    // OpenDSS +y (north) points away from the camera
    const zoneOfBus = i => (B[i][3] != null && Z[B[i][3]]) ? Z[B[i][3]].name : null;
    const busIdx = Object.fromEntries(B.map((b, i) => [b[0], i]));
    const ZPAL = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"];
    const zoneName = k => (E[k][2] != null && Z[E[k][2]]) ? Z[E[k][2]].name : null;

    const renderer = new T.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(lite ? 1.25 : 1.5, devicePixelRatio || 1));   // capped: full 1.68x HiDPI cost too much on big feeders
    renderer.outputEncoding = T.LinearEncoding;
    renderer.shadowMap.enabled = opt.theme === "day" && !lite;
    container.appendChild(renderer.domElement);
    const scene = new T.Scene(); scene.background = new T.Color(th.bg); scene.fog = new T.Fog(th.fog[0], th.fog[1], th.fog[2]);
    const cam = new T.PerspectiveCamera(36, 1, 5, 20000);
    const HOME = { pos: new T.Vector3(520, 1250, 1700), tgt: new T.Vector3(0, 0, 0) };
    cam.position.copy(HOME.pos);
    const controls = new T.OrbitControls(cam, renderer.domElement);
    controls.target.copy(HOME.tgt); controls.enableDamping = true; controls.maxPolarAngle = 1.38; controls.minDistance = 40; controls.maxDistance = 4600; controls.update();
    scene.add(new T.HemisphereLight(0xffffff, th.ground, th.amb));
    const sun = new T.DirectionalLight(th.sunCol, th.sun); sun.position.set(-900, 1400, 600); scene.add(sun);
    if (renderer.shadowMap.enabled) { sun.castShadow = true; Object.assign(sun.shadow.camera, { left: -1300, right: 1300, top: 1100, bottom: -1100, far: 4000 }); sun.shadow.mapSize.set(2048, 2048); }
    const mat = (c, o = {}) => new T.MeshStandardMaterial(Object.assign({ color: c, roughness: 0.85, metalness: 0.05, flatShading: true }, o));

    /* ground and a ring of hills (decoration) */
    const n = noise2(7), RAD = 1300;
    const hAt = (x, z) => { const r = Math.hypot(x / 1.25, z), t = Math.max(0, Math.min(1, (r - RAD) / 900)); const f = n(x / 420, z / 420) * 0.6 + n(x / 160, z / 160) * 0.3 + n(x / 60, z / 60) * 0.1; return t * t * (180 + 520 * f); };
    const gGeo = new T.PlaneGeometry(9000, 9000, 200, 200); gGeo.rotateX(-Math.PI / 2);
    const gp = gGeo.attributes.position, cols = [];
    const cA = new T.Color(th.hill[0]), cB = new T.Color(th.hill[1]), cC = new T.Color(th.hill[2]), cG = new T.Color(th.ground);
    for (let i = 0; i < gp.count; i++) { const h = hAt(gp.getX(i), gp.getZ(i)); gp.setY(i, h); const c = h < 4 ? cG : h < 160 ? cA.clone().lerp(cB, h / 160) : cB.clone().lerp(cC, Math.min(1, (h - 160) / 260)); cols.push(c.r, c.g, c.b); }
    gGeo.setAttribute("color", new T.Float32BufferAttribute(cols, 3)); gGeo.computeVertexNormals();
    const ground = new T.Mesh(gGeo, mat(0xffffff, { vertexColors: true })); ground.receiveShadow = true; scene.add(ground);
    if (th.edges) scene.add(new T.LineSegments(new T.WireframeGeometry(gGeo), new T.LineBasicMaterial({ color: th.edges, transparent: true, opacity: 0.06 })));
    if (th.stars) { const sg = new T.BufferGeometry(), sp = [], r = rng(3); for (let i = 0; i < 1400; i++) { const a = r() * Math.PI * 2, e = 0.08 + r() * 1.2, R = 7000; sp.push(R * Math.cos(e) * Math.cos(a), R * Math.sin(e), R * Math.cos(e) * Math.sin(a)); }
      sg.setAttribute("position", new T.Float32BufferAttribute(sp, 3)); scene.add(new T.Points(sg, new T.PointsMaterial({ color: 0xcfd6e6, size: 2, sizeAttenuation: false, fog: false }))); }

    const inst = (geo, material, list, colorFn) => {
      if (!list.length) return null;
      const im = new T.InstancedMesh(geo, material, list.length), m4 = new T.Matrix4(), q = new T.Quaternion(), sc = new T.Vector3();
      list.forEach(([p, r, s], i) => { q.setFromAxisAngle(new T.Vector3(0, 1, 0), r || 0); if (Array.isArray(s)) sc.set(s[0], s[1], s[2]); else sc.setScalar(s || 1); m4.compose(p, q, sc); im.setMatrixAt(i, m4); if (colorFn) im.setColorAt(i, new T.Color(colorFn(i))); });
      im.castShadow = renderer.shadowMap.enabled; scene.add(im); return im;
    };

    /* streets, poles, and the conductors merged per zone */
    const HP = big ? 18 : 30, kinds = DT.edge_kind || "", phs = DT.edge_phases || [];
    const SP = HP / 12;                                     // kit parts are in metres: a 12 m pole stands HP high
    const poles = [], perZone = {}, devs = { S: [], R: [], T: [] };
    const PK = { pole_3ph: [], pole_2ph: [], pole_1ph: [], pole_tap: [], pole_deadend: [], pole_riser: [] }, deg = {}, segs = [], segOf = {};
    /* underground cables (data: feeder_details ug_edges, read from the OpenDSS line code "ug_..."): laid on the ground with
       no poles; a riser pole where an overhead line meets a cable; transformers and switches on a cable stand on a pad */
    /* buses joined by a zero-length switch are one point (Ckt5: overhead line -> switch -> cable at a riser pole). A point
       with both overhead line and cable gets one riser pole and keeps its devices on the pole; a point with cable only has
       no pole and its transformer or switch stands on a pad. */
    const UGE = new Set(DT.ug_edges || []), devsUG = { S: [], T: [] }, ugSegs = [], grp = B.map((_, i) => i);
    const UGC = opt.theme === "night" ? "#c0732f" : opt.theme === "blueprint" ? "#ffb35c" : "#d9822b";   // cable warning colour
    const find = i => { while (grp[i] !== i) i = grp[i] = grp[grp[i]]; return i; };
    E.forEach(([a, b], k) => { if (kinds[k] === "S" && W(a).distanceTo(W(b)) < 0.5) grp[find(a)] = find(b); });
    const gOH = {}, gUG = {};
    E.forEach(([a, b], k) => { if (kinds[k] !== "L") return; const t = UGE.has(k) ? gUG : gOH; t[find(a)] = t[find(b)] = true; });
    const cableOnly = i => { const g = find(i); return !!gUG[g] && !gOH[g]; };
    const devAt = (kd, a, b, pos, ang) => { if ((kd === "T" || kd === "S") && (cableOnly(a) || cableOnly(b))) devsUG[kd].push([pos.clone().setY(0), ang, SP]); else devs[kd].push([pos, ang, 1]); };
    const pkOf = ph => ph >= 3 ? "pole_3ph" : ph === 2 ? "pole_2ph" : "pole_1ph";
    E.forEach(([a, b], k) => {
      const A = W(a), Bv = W(b), d = Bv.clone().sub(A), L = d.length(), kd0 = kinds[k];
      // a device between two buses at the same point (transformer, regulator, switch: common in OpenDSS) has no line to draw,
      // but it is still a device: place it there instead of dropping it
      if (L < 0.5) { if (kd0 === "S" || kd0 === "R" || kd0 === "T") devAt(kd0, a, b, A.clone().setY(HP + 6), 0); return; }
      const ug = UGE.has(k);
      const ang = Math.atan2(d.x, d.z), ph = phs[k] || 3, z = zoneName(k) || zoneOfBus(b) || zoneOfBus(a) || "_";
      const nSpan = ug ? 0 : lite ? 1 : Math.max(1, Math.round(L / 55));
      for (let s = 0; s < nSpan; s++) poles.push([A.clone().lerp(Bv, s / nSpan), ang, big ? [0.6, 1, 0.6] : 1]);
      for (let s = 1; s < nSpan; s++) PK[pkOf(ph)].push([A.clone().lerp(Bv, s / nSpan), ang, SP]);
      const line = kd0 === "L" || kd0 === "S";
      [a, b].forEach(x => { (deg[x] = deg[x] || []).push({ k, ang, ph, other: x === a ? b : a, ug, line }); });
      const sg = { k, a, b, A, B: Bv, ph, ang, L, tx: d.x / L, tz: d.z / L }; segs.push(sg); segOf[k] = sg; if (ug) ugSegs.push(sg);
      const r0 = ((big ? 1.0 : 0.6) + (big ? 0.25 : 0.18) * ph) * (ug ? 0.45 : 1);   // a cable is drawn thin, its warning marks show on both sides
      const cyl = new T.CylinderGeometry(r0, r0, L, 5, 1, true); cyl.rotateX(Math.PI / 2);
      const m4 = new T.Matrix4().lookAt(A, Bv, new T.Vector3(0, 1, 0)); cyl.applyMatrix4(m4); cyl.translate((A.x + Bv.x) / 2, ug ? r0 + 0.3 : HP, (A.z + Bv.z) / 2);
      (perZone[z] = perZone[z] || []).push(cyl);
      const kd = kinds[k]; if (kd === "S" || kd === "R" || kd === "T") devAt(kd, a, b, A.clone().lerp(Bv, 0.5).setY(HP + 6), ang);
    });

    /* the map on the ground, drawn from the OpenDSS bus coordinates: a road along every line, each zone as a
       district, a plain grid (the coordinates are rescaled to 0-1000, so the grid carries no units) */
    const MS = 2700, MPX = big ? 4096 : 2048, mk = MPX / MS, MC = th.map;
    const mc = document.createElement("canvas"); mc.width = mc.height = MPX; const g2 = mc.getContext("2d");
    const P2 = i => { const v = W(i); return [(v.x + MS / 2) * mk, (v.z + MS / 2) * mk]; };
    g2.fillStyle = MC.land; g2.fillRect(0, 0, MPX, MPX);
    g2.strokeStyle = MC.grid; g2.lineWidth = big ? 2 : 1.5; g2.beginPath();
    for (let u = -1000; u <= 2000; u += 100) {
      const gx = ((u - cx) * K + MS / 2) * mk, gz = (-(u - cy) * K + MS / 2) * mk;
      if (gx >= 0 && gx <= MPX) { g2.moveTo(gx, 0); g2.lineTo(gx, MPX); }
      if (gz >= 0 && gz <= MPX) { g2.moveTo(0, gz); g2.lineTo(MPX, gz); }
    }
    g2.stroke();
    const lens = E.map(([a, b]) => W(a).distanceTo(W(b))).filter(l => l > 0.5).sort((p, q) => p - q);
    const medLen = lens.length ? lens[Math.floor(lens.length / 2)] : 40;
    const distW = (big ? 30 : Math.max(34, Math.min(80, medLen * 0.9))) * mk;
    g2.lineCap = "round"; g2.lineJoin = "round";
    Z.forEach((zz, zi) => {                                  // one path per zone, so overlaps do not darken
      g2.beginPath(); let any = false;
      E.forEach(([a, b, z3], k) => { if (z3 !== zi) return; const p = P2(a), q = P2(b); g2.moveTo(p[0], p[1]); g2.lineTo(q[0], q[1]); any = true; });
      if (!any) return; g2.globalAlpha = MC.dist; g2.strokeStyle = ZPAL[zi % ZPAL.length]; g2.lineWidth = distW; g2.stroke(); g2.globalAlpha = 1;
    });
    const roadPath = test => { g2.beginPath(); E.forEach(([a, b], k) => { if (!test(phs[k] || 3)) return; const p = P2(a), q = P2(b); g2.moveTo(p[0], p[1]); g2.lineTo(q[0], q[1]); }); };
    [[ph => ph === 3, big ? 7 : 15], [ph => ph !== 3, big ? 5 : 10]].forEach(([test, w]) => {
      roadPath(test); g2.strokeStyle = MC.casing; g2.lineWidth = (w + (big ? 2 : 4)) * mk; g2.stroke();
      g2.strokeStyle = MC.road; g2.lineWidth = w * mk; g2.stroke();
    });
    if (UGE.size) {                                            // cable warning marks along the underground routes
      g2.beginPath(); UGE.forEach(k => { const p = P2(E[k][0]), q = P2(E[k][1]); g2.moveTo(p[0], p[1]); g2.lineTo(q[0], q[1]); });
      g2.setLineDash([(big ? 9 : 12) * mk, (big ? 7 : 9) * mk]); g2.strokeStyle = UGC; g2.lineWidth = (big ? 6 : 8) * mk; g2.stroke(); g2.setLineDash([]);
    }
    g2.font = `600 ${Math.round((big ? 40 : 30) * mk * (big ? 1 : 1.3))}px "Source Sans 3", system-ui, sans-serif`; g2.textAlign = "center"; g2.textBaseline = "middle";
    Z.forEach((zz, zi) => { const pts = B.map((b, i) => [b, i]).filter(([b]) => b[3] === zi).map(([, i]) => P2(i)); if (!pts.length) return;
      const lx = pts.reduce((s, p) => s + p[0], 0) / pts.length, ly = pts.reduce((s, p) => s + p[1], 0) / pts.length;
      g2.lineWidth = 6; g2.strokeStyle = MC.land; g2.strokeText(zz.name, lx, ly); g2.fillStyle = MC.label; g2.fillText(zz.name, lx, ly); });
    g2.globalCompositeOperation = "destination-in";            // fade the map edge into the ground
    const vg = g2.createRadialGradient(MPX / 2, MPX / 2, MPX * 0.38, MPX / 2, MPX / 2, MPX * 0.5); vg.addColorStop(0, "rgba(0,0,0,1)"); vg.addColorStop(1, "rgba(0,0,0,0)");
    g2.fillStyle = vg; g2.fillRect(0, 0, MPX, MPX); g2.globalCompositeOperation = "source-over";
    const mtex = new T.CanvasTexture(mc); mtex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
    const mapPlane = new T.Mesh(new T.PlaneGeometry(MS, MS).rotateX(-Math.PI / 2), new T.MeshBasicMaterial({ map: mtex, transparent: true, depthWrite: false }));
    mapPlane.position.y = 0.8; scene.add(mapPlane);
    /* minimap: the same map from above, with what the camera sees; a click flies there */
    let mm = null;
    if (opt.minimap) {
      const cv = opt.minimap, N = cv.width, base = document.createElement("canvas"); base.width = base.height = N;
      const bx = base.getContext("2d"); bx.fillStyle = MC.land; bx.fillRect(0, 0, N, N); bx.drawImage(mc, 0, 0, N, N);
      mm = { cv, ctx: cv.getContext("2d"), N, base, k: N / MS, n: 0 };
      cv.onclick = e => { const r = cv.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * MS - MS / 2, z = (e.clientY - r.top) / r.height * MS - MS / 2;
        const t = new T.Vector3(x, 0, z), off = cam.position.clone().sub(controls.target); flyTo(t.clone().add(off), t); };
    }
    const wires = {};
    Object.entries(perZone).forEach(([z, geos]) => {
      const m = new T.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.9 });
      const mesh = new T.Mesh(T.BufferGeometryUtils.mergeBufferGeometries(geos), m); scene.add(mesh); wires[z] = { mesh, m };
      geos.forEach(g => g.dispose());
    });
    /* kit colours per role, from the theme */
    const KC = { wall: th.wall, roof: th.roof, trim: new T.Color(th.wall).lerp(new T.Color(th.roof), 0.5).getHex(), wood: th.wood, ins: opt.theme === "blueprint" ? 0x9fd2ff : 0xcfd4da,
      guy: 0x7a7a7a, conduit: 0x7a7a7a, trunk: th.trunk, leaf: th.leaf, body: th.bird, wing_l: th.bird, wing_r: th.bird, pole: opt.theme === "day" ? 0x6d7076 : 0x55585e,
      fence: opt.theme === "day" ? 0x8a8f96 : 0x5a5f66, steel: opt.theme === "day" ? 0x8a8f96 : 0x6a6f76, glass: 0x2b3440, wheel: 0x151515, pad: 0x9a978f, cab: 0x5f7d5a, cover: 0x555555 };
    const KM = {};
    const lampMat = mat(0xfff1c0, { emissive: 0xfff1c0, emissiveIntensity: opt.theme === "day" ? 0 : 1.2 });
    const winMatK = new T.MeshBasicMaterial({ color: 0xffffff });   // unlit: each window shows its instance colour, lit (winOn) or dark (winOff)
    /* A material is never shared between instanced meshes with and without per-instance colours: three.js r128
       keeps the shader it compiled for the first one, and a mesh without instanceColor then fails to draw. */
    const kitMat = (role, tinted) => role === "lamp" ? lampMat : role === "win" ? winMatK
      : tinted ? (KM["t:" + role] = KM["t:" + role] || mat(0xffffff)) : (KM[role] = KM[role] || mat(KC[role] != null ? KC[role] : 0x888888));
    const putKit = (part, list, roles, colourOf) => (kit && list.length && kit.parts[part]) ? Object.entries(kit.parts[part]).filter(([r]) => !roles || roles.includes(r))
      .map(([role, g]) => { const cf = role === "win" ? () => th.winOn : role === "body" && colourOf ? colourOf : null; return { role, im: inst(g, kitMat(role, !!cf), list, cf) }; }) : [];
    /* poles (illustration: the models give bus positions, not pole positions). Always a pole where 3+ lines meet
       (tap pole), at a line end (dead-end pole, its guy pointing away from the line) and at a bend; a bus the line
       runs straight through gets one only when no other pole stands within GAP, so short segments do not read as a
       fence. Pole kind by phase count. Big feeders draw the wood only. */
    const GAP = 45, cellOfP = new Map(), pkey = (i, j) => i + "," + j;
    const addP = p => { const k = pkey(Math.floor(p.x / GAP), Math.floor(p.z / GAP)); if (!cellOfP.has(k)) cellOfP.set(k, []); cellOfP.get(k).push(p); };
    const nearP = p => { const i = Math.floor(p.x / GAP), j = Math.floor(p.z / GAP);
      for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (const q of cellOfP.get(pkey(i + a, j + b)) || []) if ((q.x - p.x) ** 2 + (q.z - p.z) ** 2 < GAP * GAP) return true; return false; };
    Object.values(PK).forEach(l => l.forEach(([p]) => addP(p)));    // the span poles along long segments
    const thru = [], riserDone = new Set();
    Object.entries(deg).forEach(([bi, l]) => { const p = W(+bi), ph = Math.max(...l.map(o => o.ph));
      const g = find(+bi);
      if (gUG[g]) { if (!gOH[g] || riserDone.has(g)) return;                       // cable only: nothing above ground
        riserDone.add(g); PK.pole_riser.push([p, (l.find(o => o.line && !o.ug) || l[0]).ang, SP]); addP(p); return; }
      if (l.length >= 3) { PK.pole_tap.push([p, l[0].ang, SP]); addP(p); }
      else if (l.length === 1) { const o = W(l[0].other); PK.pole_deadend.push([p, Math.atan2(p.x - o.x, p.z - o.z), SP]); addP(p); }
      else { const u = W(l[0].other).sub(p).normalize(), v = W(l[1].other).sub(p).normalize();
        if (u.dot(v) > -0.94) { PK[pkOf(ph)].push([p, l[0].ang, SP]); addP(p); } else thru.push([p, l[0].ang, ph]); } });
    thru.forEach(([p, ang, ph]) => { if (!nearP(p)) { PK[pkOf(ph)].push([p, ang, SP]); addP(p); } });
    let poleCount = 0, poleList = poles;
    if (kit) {
      const total = Object.values(PK).reduce((n2, l) => n2 + l.length, 0), every = lite && total > 6000 ? Math.ceil(total / 6000) : 1;
      Object.entries(PK).forEach(([k2, l]) => { const ll = every > 1 ? l.filter((_, i) => i % every === 0) : l; poleCount += ll.length; putKit(k2, ll, lite ? ["wood", "guy", "conduit"] : null); });
    } else {
      const poleGeo = new T.CylinderGeometry(0.9, 1.2, HP, 5); poleGeo.translate(0, HP / 2, 0);
      const armGeo = new T.BoxGeometry(12, 1.1, 1.1); armGeo.translate(0, HP - 2, 0);
      poleList = poles.length > 6000 ? poles.filter((_, i) => i % Math.ceil(poles.length / 6000) === 0) : poles;
      inst(poleGeo, mat(th.wood), poleList); inst(armGeo, mat(th.wood), poleList); poleCount = poleList.length;
    }
    /* devices: SolidWorks models when a kind has at most 150 of them, simple shapes otherwise (hundreds of detailed
       transformers cost millions of triangles a frame) */
    const glbInst = (name, list, hM) => {
      const root = kit && kit.glbs[name]; if (!root || !list.length || (lite && list.length > 150)) return false;
      root.updateMatrixWorld(true);
      const bb = new T.Box3().setFromObject(root), sz = bb.getSize(new T.Vector3()), s0 = hM * SP / Math.max(sz.y, 1e-6), c = bb.getCenter(new T.Vector3());
      const base = new T.Matrix4().makeScale(s0, s0, s0).multiply(new T.Matrix4().makeTranslation(-c.x, -bb.min.y, -c.z));
      root.traverse(o => { if (!o.isMesh) return;
        const im = new T.InstancedMesh(o.geometry, o.material, list.length), m4 = new T.Matrix4(), q = new T.Quaternion(), up = new T.Vector3(0, 1, 0), one = new T.Vector3(1, 1, 1);
        list.forEach(([pp, r], i) => { q.setFromAxisAngle(up, r || 0); m4.compose(pp, q, one).multiply(base).multiply(o.matrixWorld); im.setMatrixAt(i, m4); });
        scene.add(im); });
      return true;
    };
    const atY = (l, y) => l.map(([pp, r]) => [pp.clone().setY(y), r, 1]);
    const side = ([p, r, s2]) => [p.clone().add(new T.Vector3(Math.cos(r) * 7 * SP / 2.5, 0, -Math.sin(r) * 7 * SP / 2.5)), r, s2];   // beside the cable
    putKit("padmount_tx", devsUG.T.map(side)); putKit("ug_switchgear", devsUG.S.map(side));
    const pits = []; ugSegs.forEach(sg => { const n2 = Math.max(1, Math.floor(sg.L / 80)); for (let i = 0; i < n2; i++) pits.push([sg.A.clone().lerp(sg.B, (i + 0.5) / n2).setY(0.4), sg.ang, SP]); });
    putKit("cable_pit", pits);
    const devModel = { S: glbInst("auto_switch", atY(devs.S, HP * 0.72), 1.2), R: glbInst("regulator", atY(devs.R, 0), 2.6), T: glbInst("transformer", atY(devs.T, HP * 0.6), 1.6) };
    if (!devModel.S) inst(new T.BoxGeometry(7, 7, 7), new T.MeshBasicMaterial({ color: PAL.sw }), devs.S);
    if (!devModel.R) inst(new T.CylinderGeometry(4, 4, 9, 8), new T.MeshBasicMaterial({ color: PAL.reg }), devs.R);
    if (!devModel.T) inst(new T.CylinderGeometry(3.2, 3.2, 7, 8), mat(PAL.xf), devs.T);
    const capList = (DT.caps || []).filter(c => B[c[0]]).map(c => [W(c[0]).setY(HP - 6), 0, 1]);
    devModel.cap = glbInst("capacitor", atY(capList, HP * 0.7), 1.1);
    if (!devModel.cap) inst(new T.CylinderGeometry(2.5, 2.5, 8, 6), new T.MeshBasicMaterial({ color: PAL.cap }), capList);

    /* occupancy grid over the ground map: roads (the line corridors) first, then the substation yard, buildings, trees */
    const roadHalf = ph => ((ph >= 3 ? (big ? 7 : 15) : (big ? 5 : 10)) + (big ? 2 : 4)) / 2;
    const cell = Math.max(1.5, MS / 1600), half = MS / 2, NG = Math.ceil(MS / cell), grid = new Uint8Array(NG * NG);
    const gi = (x, z) => { const i = Math.floor((x + half) / cell), j = Math.floor((z + half) / cell); return i < 0 || j < 0 || i >= NG || j >= NG ? -1 : j * NG + i; };
    const segDist = (px, pz, sg) => { let t = ((px - sg.A.x) * sg.tx + (pz - sg.A.z) * sg.tz); t = Math.max(0, Math.min(sg.L, t)); return Math.hypot(px - sg.A.x - t * sg.tx, pz - sg.A.z - t * sg.tz); };
    segs.forEach(sg => { const w = roadHalf(sg.ph), x0 = Math.min(sg.A.x, sg.B.x) - w, x1 = Math.max(sg.A.x, sg.B.x) + w, z0 = Math.min(sg.A.z, sg.B.z) - w, z1 = Math.max(sg.A.z, sg.B.z) + w;
      for (let z = z0; z <= z1; z += cell) for (let x = x0; x <= x1; x += cell) { const id = gi(x, z); if (id >= 0 && segDist(x, z, sg) <= w) grid[id] = 1; } });
    const head0 = F.head_bus != null ? F.head_bus : 0, yard = W(head0);
    for (let z = yard.z - 40; z <= yard.z + 40; z += cell) for (let x = yard.x - 50; x <= yard.x + 50; x += cell) { const id = gi(x, z); if (id >= 0) grid[id] = 1; }

    /* buildings: one per load point, windows lit while the zone has supply. Kit: kind from the load's kW band,
       set back from the nearest line and facing it, never on a road or on another building (counted in stats) */
    const loads = (DT.loads || []).filter(l => B[l[0]]);
    const winMeshes = [], stats = { loads: loads.length, placed: 0, moved: 0, ring: 0, forced: 0 };   // ring: placed by the wider ring search
    if (kit) {
      const band = k => k < 10 ? "rural_house" : k < 30 ? "house" : k < 80 ? "shop" : k < 200 ? "apartment" : k < 500 ? "office" : "factory";
      const KS = big ? 0.9 : SP;                                    // building size per metre: the same as the poles (illustrative)
      const allAdj = {}; E.forEach(([a, b], k) => { (allAdj[a] = allAdj[a] || []).push(b); (allAdj[b] = allAdj[b] || []).push(a); });
      const segNear = bi => { if (deg[bi]) return segOf[deg[bi][0].k]; const seen = new Set([bi]), q = [bi];
        while (q.length) { const x = q.shift(); if (deg[x]) return segOf[deg[x][0].k]; (allAdj[x] || []).forEach(y => { if (!seen.has(y)) { seen.add(y); q.push(y); } }); if (seen.size > 400) break; } return segs[0]; };
      const fits = (x, z, ux, uz, w, d) => { const vx = -uz, vz = ux; for (let a1 = -w / 2; a1 <= w / 2; a1 += cell) for (let b1 = -d / 2; b1 <= d / 2; b1 += cell) { const id = gi(x + ux * a1 + vx * b1, z + uz * a1 + vz * b1); if (id < 0 || grid[id]) return false; } return true; };
      const mark = (x, z, ux, uz, w, d) => { const vx = -uz, vz = ux; for (let a1 = -w / 2; a1 <= w / 2; a1 += cell) for (let b1 = -d / 2; b1 <= d / 2; b1 += cell) { const id = gi(x + ux * a1 + vx * b1, z + uz * a1 + vz * b1); if (id >= 0) grid[id] = 2; } };
      const byKind = {};
      loads.forEach(([bi, k]) => {
        const kind = band(k), sz = kit.man.parts[kind].size_m, w = sz[0] * KS, d = sz[1] * KS, sg = segNear(bi); if (!sg) return;
        const p = W(bi), rw = roadHalf(sg.ph) + (big ? 2 : 4); let done = false, tries = 0;
        for (let ring = 0; ring < 6 && !done; ring++) for (let j = 0; j < 14 && !done; j++) for (const side of [1, -1]) {
          if (done) break; tries++;
          const along = (j % 2 ? 1 : -1) * Math.ceil(j / 2) * (w + 2), back = rw + d / 2 + ring * (d + 3), nx = -sg.tz * side, nz = sg.tx * side;
          const x = p.x + sg.tx * along + nx * back, z = p.z + sg.tz * along + nz * back;
          if (fits(x, z, sg.tx, sg.tz, w, d)) { mark(x, z, sg.tx, sg.tz, w, d); (byKind[kind] = byKind[kind] || []).push({ v: new T.Vector3(x, 0, z), r: Math.atan2(-nx, -nz), zone: zoneOfBus(bi) }); stats.placed++; if (tries > 1) stats.moved++; done = true; }
        }
        /* many loads can sit on one point (Ckt7 has 168 at one transformer): when the road side is full, search square
           rings around the point, aligned with the line, for the nearest free plot (a small neighbourhood) */
        if (!done) { const st = Math.max(w, d) + 2, ux = sg.tx, uz = sg.tz, vx = -uz, vz = ux;
          for (let k2 = 1; k2 <= 40 && !done; k2++) for (let t2 = 0; t2 < 8 * k2 && !done; t2++) {
            const sd = Math.floor(t2 / (2 * k2)), o = t2 % (2 * k2) - k2;
            const a2 = sd === 0 ? o : sd === 1 ? k2 : sd === 2 ? -o : -k2, b2 = sd === 0 ? -k2 : sd === 1 ? o : sd === 2 ? k2 : -o;
            const x = p.x + (ux * a2 + vx * b2) * st, z = p.z + (uz * a2 + vz * b2) * st;
            if (!fits(x, z, ux, uz, w, d)) continue;
            const side = b2 >= 0 ? 1 : -1; mark(x, z, ux, uz, w, d);
            (byKind[kind] = byKind[kind] || []).push({ v: new T.Vector3(x, 0, z), r: Math.atan2(-vx * side, -vz * side), zone: zoneOfBus(bi) });
            stats.placed++; stats.moved++; stats.ring++; done = true; } }
        if (!done) { const x = p.x - sg.tz * (rw + d / 2), z = p.z + sg.tx * (rw + d / 2); (byKind[kind] = byKind[kind] || []).push({ v: new T.Vector3(x, 0, z), r: Math.atan2(sg.tz, -sg.tx), zone: zoneOfBus(bi) }); stats.placed++; stats.forced++; }
      });
      Object.entries(byKind).forEach(([kind, l]) => { const made = putKit(kind, l.map(o => [o.v, o.r, KS]));
        made.forEach(({ role, im }) => { if (role === "win") winMeshes.push({ im, zones: l.map(o => o.zone) }); }); });
      stats.kinds = Object.fromEntries(Object.entries(byKind).map(([k2, l]) => [k2, l.length]));
    } else {
      const kw = loads.map(l => l[1]).sort((p1, q1) => p1 - q1), q1 = kw[Math.floor(kw.length / 3)] || 0, q2 = kw[Math.floor(2 * kw.length / 3)] || 0;
      const rb = rng(11), bodies = [], bands = [], bandZone = [], scaleB = big ? 0.38 : 1;
      loads.forEach(([bi, k]) => {
        const dims = k <= q1 ? [16, 13, 16] : k <= q2 ? [22, 24, 22] : [28, 50, 28];
        const ang = rb() * Math.PI * 2, off = (big ? 12 : 30) + rb() * (big ? 10 : 22), p = W(bi).add(new T.Vector3(Math.cos(ang) * off, 0, Math.sin(ang) * off));
        const rot = Math.round(rb() * 4) * Math.PI / 2, s2 = scaleB;
        bodies.push([p.clone().setY(dims[1] * s2 / 2), rot, [dims[0] * s2, dims[1] * s2, dims[2] * s2]]);
        bands.push([p.clone().setY(dims[1] * s2 * 0.62), rot, [dims[0] * s2 + 0.6, 3 * s2, dims[2] * s2 + 0.6]]);
        bandZone.push(zoneOfBus(bi));
      });
      const unit = new T.BoxGeometry(1, 1, 1);
      inst(unit, mat(th.wall), bodies);
      const winIM = inst(unit, winMatK, bands, () => th.winOn);
      if (winIM) winMeshes.push({ im: winIM, zones: bandZone });
      stats.placed = loads.length;
    }

    /* trees (decoration) and the substation */
    const trees = [], rt = rng(5), TK = { tree_broadleaf: [], tree_conifer: [], bush: [] }, ST = big ? 1.6 : 2.6;
    for (let i = 0; i < 2400 && trees.length < (lite ? 260 : 420); i++) { const x = (rt() - 0.5) * 2900, z = (rt() - 0.5) * 2300, y = hAt(x, z); if (y > 260) continue;
      const inside = Math.hypot(x / 1.25, z) < RAD * (lite ? 1.0 : 0.85);
      if (inside) { const id = gi(x, z); if (lite || id < 0 || grid[id] || rt() < 0.55) continue; grid[id] = 3; }   // in town only on free ground
      const sc = 0.7 + rt() * 0.8, r2 = rt(); trees.push([new T.Vector3(x, y, z), rt() * 6, sc]);
      TK[r2 < 0.55 ? "tree_broadleaf" : r2 < 0.85 ? "tree_conifer" : "bush"].push([new T.Vector3(x, y, z), rt() * 6, sc * ST]); }
    if (kit) Object.entries(TK).forEach(([k2, l]) => putKit(k2, l));
    else { const leaf = new T.ConeGeometry(9, 26, 6); leaf.translate(0, 22, 0); const trunk = new T.CylinderGeometry(1.2, 1.6, 10, 5); trunk.translate(0, 5, 0); inst(leaf, mat(th.leaf), trees); inst(trunk, mat(th.trunk), trees); }
    const head = head0, s0 = yard;
    const pad = new T.Mesh(new T.BoxGeometry(80, 2, 60), mat(opt.theme === "day" ? 0xbdbab2 : 0x23262b)); pad.position.copy(s0).setY(1); scene.add(pad);
    if (kit && kit.glbs.substation) {                         // SolidWorks substation, Fusion fence and busbar gantry (illustration)
      const o = kit.glbs.substation.clone(), bb = new T.Box3().setFromObject(o), s2 = 9 * SP / Math.max(bb.getSize(new T.Vector3()).y, 1e-6);
      o.scale.setScalar(s2); o.position.set(s0.x - 12, 2 - bb.min.y * s2, s0.z); scene.add(o);
      const pw = 3.1 * SP, fence = [];
      for (let x = -40 + pw / 2; x < 40; x += pw) { fence.push([new T.Vector3(s0.x + x, 0, s0.z - 30), 0, SP], [new T.Vector3(s0.x + x, 0, s0.z + 30), 0, SP]); }
      for (let z = -30 + pw / 2; z < 30; z += pw) { fence.push([new T.Vector3(s0.x - 40, 0, s0.z + z), Math.PI / 2, SP], [new T.Vector3(s0.x + 40, 0, s0.z + z), Math.PI / 2, SP]); }
      putKit("sub_fence", fence); putKit("sub_gantry", [[new T.Vector3(s0.x + 20, 0, s0.z), Math.PI / 2, SP]]);
    } else { const blk = new T.Mesh(new T.BoxGeometry(34, 22, 26), mat(th.roof)); blk.position.copy(s0).setY(12); scene.add(blk); }

    /* street lights along the three-phase roads, and cars on routes from the substation (illustration; small feeders) */
    const lights = [];
    if (kit && !lite) segs.forEach(sg => { if (sg.ph < 3) return; const n2 = Math.floor(sg.L / 110), off = roadHalf(sg.ph) + 1;
      for (let i = 0; i < n2; i++) { const f = (i + 0.5) / n2; lights.push([new T.Vector3(sg.A.x + (sg.B.x - sg.A.x) * f + sg.tz * off, 0, sg.A.z + (sg.B.z - sg.A.z) * f - sg.tx * off), Math.atan2(-sg.tx, -sg.tz), SP]); } });
    putKit("street_light", lights);
    const cars = [], carIms = {};
    if (kit && !lite) {
      const par = {}, seen = new Set([head]), q = [head];
      while (q.length) { const x = q.shift(); (deg[x] || []).forEach(o => { if (!seen.has(o.other)) { seen.add(o.other); par[o.other] = x; q.push(o.other); } }); }
      const routes = Object.keys(deg).map(Number).filter(b2 => deg[b2].length === 1 && b2 !== head).map(leaf => { const pts = []; for (let x = leaf; x != null; x = par[x]) { pts.push(W(x)); if (x === head) break; } return pts.reverse(); }).filter(r => r.length > 2);
      const CC = [0xc0392b, 0x2e86de, 0xd6d6d6, 0x27ae60, 0xf1c40f], rc = rng(13);
      for (let i = 0; i < Math.min(24, routes.length * 2); i++) { const r = routes[i % routes.length]; let Lr = 0; for (let j = 1; j < r.length; j++) Lr += r[j].distanceTo(r[j - 1]);
        cars.push({ r, Lr, u: rc(), sp: (20 + rc() * 14) / Lr, lane: (i % 2 ? 1 : -1) * 3.2, kind: i % 5 === 0 ? "truck" : "car", col: CC[i % CC.length] }); }
      ["car", "truck"].forEach(kind => { const l = cars.filter(c => c.kind === kind); if (!l.length) return;
        carIms[kind] = { l, ims: putKit(kind, l.map(() => [new T.Vector3(0, -50, 0), 0, SP]), null, i => l[i].col).map(o => o.im) }; });
    }

    /* zone-head markers (pickable), the alert, flow dots */
    const anchors = { src: s0.clone().setY(70) }, markers = {}, pickables = [];
    Z.forEach(z => { if (z.start == null || !B[z.start]) return; const p = W(z.start);
      const m = new T.Mesh(new T.OctahedronGeometry(big ? 7 : 8), new T.MeshBasicMaterial({ color: th.mark })); m.position.copy(p).setY(HP + 22); m.userData.key = z.name; scene.add(m);
      const ring = new T.Mesh(new T.TorusGeometry(13, 1.2, 6, 24), new T.MeshBasicMaterial({ color: PAL.accent })); ring.rotation.x = Math.PI / 2; ring.position.copy(m.position); ring.visible = false; scene.add(ring);
      markers[z.name] = { m, ring }; pickables.push(m); anchors[z.name] = m.position.clone().setY(HP + 34); });
    const core = new T.Mesh(new T.SphereGeometry(9, 16, 12), new T.MeshBasicMaterial({ color: PAL.bad })); core.userData.key = "alert"; scene.add(core); pickables.push(core);
    const fl = new T.PointLight(PAL.bad, 2.2, 420, 2); scene.add(fl);
    const fring = new T.Mesh(new T.RingGeometry(30, 36, 48), new T.MeshBasicMaterial({ color: PAL.bad, transparent: true, opacity: 0.8, side: T.DoubleSide })); fring.rotation.x = -Math.PI / 2; scene.add(fring);
    const beam = new T.Mesh(new T.CylinderGeometry(1.4, 1.4, 260, 8, 1, true), new T.MeshBasicMaterial({ color: PAL.bad, transparent: true, opacity: 0.45 })); scene.add(beam);
    const alertG = [core, fl, fring, beam]; alertG.forEach(o => { o.visible = false; });

    /* birds (decoration) */
    const birds = [], rbd = rng(9), birdIm = {}, BS = SP * 3;      // birds drawn 3x the scale of the rest, to be seen at all
    for (let f = 0; f < 3; f++) { const c0 = new T.Vector3((rbd() - 0.5) * 1200, 170 + rbd() * 120, (rbd() - 0.5) * 900), R0 = 160 + rbd() * 220;
      for (let i = 0; i < 8; i++) birds.push({ c0, R0: R0 + (rbd() - 0.5) * 50, ph: rbd() * 6.28, sp: 0.06 + rbd() * 0.03, dy: (rbd() - 0.5) * 30, fl: rbd() * 6.28 }); }
    if (kit) putKit("bird", birds.map(() => [new T.Vector3(0, -50, 0), 0, BS])).forEach(({ role, im }) => { birdIm[role] = im; });
    else { const bMat = new T.MeshBasicMaterial({ color: th.bird, side: T.DoubleSide }), wing = new T.BufferGeometry(); wing.setAttribute("position", new T.Float32BufferAttribute([0, 0, 0, 7, 0, 2.5, 0, 0, 5], 3));
      birds.forEach(o => { const b = new T.Group(), l = new T.Mesh(wing, bMat), rr = new T.Mesh(wing, bMat); rr.scale.x = -1; b.add(l, rr); scene.add(b); Object.assign(o, { b, l, rr }); }); }

    let composer = null;
    if (th.bloom && !lite) { composer = new T.EffectComposer(renderer); composer.addPass(new T.RenderPass(scene, cam)); composer.addPass(new T.UnrealBloomPass(new T.Vector2(512, 512), th.bloom[0], th.bloom[1], th.bloom[2])); }
    const resize = () => { const w = container.clientWidth, h = container.clientHeight; if (!w || !h) return; renderer.setSize(w, h); cam.aspect = w / h; cam.updateProjectionMatrix(); if (composer) composer.setSize(w, h); };
    resize(); const ro = new ResizeObserver(resize); ro.observe(container);
    renderer.domElement.addEventListener("webglcontextlost", e => e.preventDefault());

    let fly = null;
    const flyTo = (to, tgt, ms = 900) => { fly = { t0: performance.now(), ms: reduce ? 1 : ms, p0: cam.position.clone(), q0: controls.target.clone(), p1: to, q1: tgt }; };
    const zc = z => { const i = Z.findIndex(x => x.name === z); return new T.Color(ZPAL[(i < 0 ? 0 : i) % ZPAL.length]).lerp(new T.Color(0xffffff), th.wireMix).getHex(); };
    const api = {
      PAL, counts: { lines: E.length, poles: poleCount, buildings: loads.length, switches: devs.S.length + devsUG.S.length, regulators: devs.R.length, transformers: devs.T.length + devsUG.T.length, caps: capList.length,
        ug: UGE.size, risers: PK.pole_riser.length, padmounts: devsUG.T.length, ugSwitchgear: devsUG.S.length, pits: pits.length },
      stats, kit: !!kit, devModel, renderer, scene, quality: { ms: null, reduced: false }, ugColour: UGC,
      /* frame cost measured, not guessed: draw n frames back to back and wait for the GPU to finish (readPixels), so the
         browser's frame pacing (30/s when the window is not focused) does not hide or fake the cost. view "home" = overview. */
      bench(n = 20, view) {
        if (view === "home") { cam.position.copy(HOME.pos); controls.target.copy(HOME.tgt); controls.update(); }
        else if (Array.isArray(view)) { cam.position.set(view[0], view[1], view[2]); controls.target.set(view[3], view[4], view[5]); controls.update(); }
        const gl = renderer.getContext(), px = new Uint8Array(4), draw = () => { if (composer) composer.render(); else renderer.render(scene, cam); };
        const sync = () => gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
        draw(); sync(); renderer.info.autoReset = false; renderer.info.reset();
        const a0 = performance.now(); for (let i = 0; i < n; i++) draw(); sync(); const ms = (performance.now() - a0) / n;
        const r = { ms: +ms.toFixed(2), calls: Math.round(renderer.info.render.calls / n), triangles: Math.round(renderer.info.render.triangles / n),
          px: [renderer.domElement.width, renderer.domElement.height], bloom: !!composer, shadows: renderer.shadowMap.enabled };
        renderer.info.autoReset = true; return r;
      },
      project(key) { const v0 = anchors[key]; if (!v0) return [0, 0, false]; const v = v0.clone().project(cam), w = container.clientWidth, h = container.clientHeight; return [(v.x + 1) / 2 * w, (1 - v.y) / 2 * h, v.z < 1 && Math.abs(v.x) < 1.2 && Math.abs(v.y) < 1.2]; },
      home() { flyTo(HOME.pos.clone(), HOME.tgt.clone()); },
      topDown() { const t = controls.target.clone(); flyTo(t.clone().add(new T.Vector3(0, 2300, 1)), t); },
      flyTo(key) { const a = anchors[key]; if (!a) return; const t = a.clone().setY(0), off = cam.position.clone().sub(controls.target).setLength(big ? 700 : 950); flyTo(t.clone().add(off), t); },
      zoom(f) { const off = cam.position.clone().sub(controls.target).multiplyScalar(f); flyTo(controls.target.clone().add(off), controls.target.clone(), 400); },
      /* state(zone) -> "live" | "dark" | "iso" | "tie"; layer "state" or "zone"; tint(zone) -> a CSS colour per zone
         (for instance the model's accuracy in that zone) wins over both when it gives one */
      setZones(state, layer, tint) {
        Object.entries(wires).forEach(([z, w]) => { const s = state ? state(z) : "live";
          const c = s === "dark" ? PAL.dark : s === "iso" ? PAL.iso : s === "tie" ? PAL.tie : layer === "zone" ? zc(z) : new T.Color(PAL.live).lerp(new T.Color(zc(z)), 0.35).getHex();
          const tc = tint ? tint(z) : null;
          if (tc) w.m.color.set(tc); else w.m.color.setHex(layer === "zone" && s === "live" ? zc(z) : c); w.m.opacity = s === "dark" ? (opt.theme === "day" ? 0.8 : 0.45) : 0.95; });
        winMeshes.forEach(({ im, zones }) => { zones.forEach((z, i) => { const s = state ? state(z) : "live"; im.setColorAt(i, new T.Color(s === "live" || s === "tie" ? th.winOn : th.winOff)); }); im.instanceColor.needsUpdate = true; });
      },
      setSelected(z) { Object.entries(markers).forEach(([k, o]) => { o.ring.visible = k === z; o.m.material.color.setHex(k === z ? PAL.accent : th.mark); }); },
      setAlert(busName) { const i = busName != null ? busIdx[busName] : undefined; alertG.forEach(o => { o.visible = i != null; }); if (i == null) { delete anchors.alert; return; }
        const p = W(i); core.position.copy(p).setY(HP); fl.position.copy(core.position); fring.position.copy(p).setY(1.5); beam.position.copy(p).setY(130); anchors.alert = p.clone().setY(HP + 40); },
      dispose() { stopped = true; ro.disconnect(); scene.traverse(o => { if (o.geometry && !o.geometry.userData.kit) o.geometry.dispose(); }); renderer.dispose(); renderer.forceContextLoss(); renderer.domElement.remove(); },
    };
    const ray = new T.Raycaster(), ndc = new T.Vector2(); let down = null;
    const hitAt = e => { const rc = renderer.domElement.getBoundingClientRect(); ndc.set((e.clientX - rc.left) / rc.width * 2 - 1, -((e.clientY - rc.top) / rc.height) * 2 + 1); ray.setFromCamera(ndc, cam); return ray.intersectObjects(pickables.filter(o => o.visible))[0]; };
    renderer.domElement.addEventListener("pointerdown", e => { down = [e.clientX, e.clientY]; });
    renderer.domElement.addEventListener("pointerup", e => { if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return; const h = hitAt(e); if (opt.onPick) opt.onPick(h ? h.object.userData.key : null); });
    renderer.domElement.addEventListener("pointermove", e => { renderer.domElement.style.cursor = hitAt(e) ? "pointer" : "grab"; });

    const mmRay = new T.Raycaster(), mmV = new T.Vector2(), hx = n => "#" + (n >>> 0).toString(16).padStart(6, "0");
    const drawMini = () => {
      const { ctx, N, base, k } = mm; ctx.clearRect(0, 0, N, N); ctx.drawImage(base, 0, 0);
      const pts = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, y]) => { mmV.set(x, y); mmRay.setFromCamera(mmV, cam); const o = mmRay.ray.origin, d = mmRay.ray.direction;
        const t = d.y < -0.02 ? Math.min(-o.y / d.y, 6000) : 6000, p = o.clone().addScaledVector(d, t); return [(p.x + MS / 2) * k, (p.z + MS / 2) * k]; });
      ctx.beginPath(); pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.closePath();
      ctx.globalAlpha = 0.18; ctx.fillStyle = hx(PAL.accent); ctx.fill(); ctx.globalAlpha = 1; ctx.strokeStyle = hx(PAL.accent); ctx.lineWidth = Math.max(1.5, N / 110); ctx.stroke();
      const tg = controls.target; ctx.fillStyle = hx(PAL.accent); ctx.beginPath(); ctx.arc((tg.x + MS / 2) * k, (tg.z + MS / 2) * k, Math.max(2.5, N / 55), 0, 7); ctx.fill();
      if (core.visible) { ctx.fillStyle = hx(PAL.bad); ctx.beginPath(); ctx.arc((core.position.x + MS / 2) * k, (core.position.z + MS / 2) * k, Math.max(3.5, N / 40), 0, 7); ctx.fill(); }
      ctx.font = `700 ${Math.round(N / 12)}px system-ui, sans-serif`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.lineWidth = 4; ctx.strokeStyle = MC.land; ctx.strokeText("N", N * 0.1, N * 0.1); ctx.fillStyle = MC.label; ctx.fillText("N", N * 0.1, N * 0.1);
      ctx.beginPath(); ctx.moveTo(N * 0.1, N * 0.155); ctx.lineTo(N * 0.1, N * 0.24); ctx.strokeStyle = MC.label; ctx.lineWidth = 2; ctx.stroke();
    };
    /* a slow GPU (measured, not guessed): time three frames once, GPU included; past opt.slowMs (12 ms) a frame, drop the
       bloom, the shadows and the HiDPI pixels. Every part stays in the scene. */
    let tuned = false;
    const tune = () => { tuned = true; const r = api.bench(3); api.quality.ms = r.ms; if (r.ms <= (opt.slowMs || 12)) return;
      api.quality.reduced = true; composer = null; sun.castShadow = false; renderer.shadowMap.enabled = false; renderer.setPixelRatio(1); resize(); };
    const t0 = performance.now(); let stopped = false, lastT = t0, renderErr = null;
    const FM = new T.Matrix4(), FQ = new T.Quaternion(), FW = new T.Quaternion(), FV = new T.Vector3(), FY = new T.Vector3(0, 1, 0), FX = new T.Vector3(1, 0, 0), FS = new T.Vector3(BS, BS, BS), FC = new T.Vector3(SP, SP, SP);
    const frame = now => {
      if (stopped) return; const t = (now - t0) / 1000, dt = Math.min(0.1, (now - lastT) / 1000); lastT = now;
      if (!container.clientWidth) { requestAnimationFrame(frame); return; }   // panel parked off-screen: draw nothing
      if (!tuned) try { tune(); } catch (e) { console.warn("feeder3d: quality check failed", e); }
      if (fly) { const u = Math.min(1, (now - fly.t0) / fly.ms), e = 1 - Math.pow(1 - u, 3); cam.position.lerpVectors(fly.p0, fly.p1, e); controls.target.lerpVectors(fly.q0, fly.q1, e); if (u >= 1) fly = null; }
      if (!reduce) {
        if (birdIm.body) {
          birds.forEach((o, i) => { const a = o.ph + t * o.sp * 6.28 / 6; FV.set(o.c0.x + Math.cos(a) * o.R0, o.c0.y + o.dy + Math.sin(t * 0.7 + o.ph) * 6, o.c0.z + Math.sin(a) * o.R0);
            FQ.setFromAxisAngle(FY, -a); FM.compose(FV, FQ, FS); birdIm.body.setMatrixAt(i, FM);
            const w = Math.sin(t * 9 + o.fl) * 0.6; FW.setFromAxisAngle(FX, w); FM.compose(FV, FQ.clone().multiply(FW), FS); birdIm.wing_l.setMatrixAt(i, FM);
            FW.setFromAxisAngle(FX, -w); FM.compose(FV, FQ.clone().multiply(FW), FS); birdIm.wing_r.setMatrixAt(i, FM); });
          Object.values(birdIm).forEach(im => { im.instanceMatrix.needsUpdate = true; });
        } else birds.forEach(o => { const a = o.ph + t * o.sp * 6.28 / 6; o.b.position.set(o.c0.x + Math.cos(a) * o.R0, o.c0.y + o.dy + Math.sin(t * 0.7 + o.ph) * 6, o.c0.z + Math.sin(a) * o.R0); o.b.rotation.y = -a; const w = Math.sin(t * 9 + o.fl) * 0.6; o.l.rotation.z = w; o.rr.rotation.z = -w; });
        Object.values(carIms).forEach(({ l, ims }) => { l.forEach((c, i) => { c.u = (c.u + c.sp * dt) % 1; let d2 = c.u * c.Lr, j = 1;
            for (; j < c.r.length; j++) { const L2 = c.r[j].distanceTo(c.r[j - 1]); if (d2 <= L2) break; d2 -= L2; } j = Math.min(j, c.r.length - 1);
            const A2 = c.r[j - 1], B2 = c.r[j], L3 = A2.distanceTo(B2) || 1, tx = (B2.x - A2.x) / L3, tz = (B2.z - A2.z) / L3;
            FV.set(A2.x + tx * d2 - tz * c.lane, 1, A2.z + tz * d2 + tx * c.lane); FQ.setFromAxisAngle(FY, Math.atan2(tz, -tx)); FM.compose(FV, FQ, FC); ims.forEach(im => im.setMatrixAt(i, FM)); });
          ims.forEach(im => { im.instanceMatrix.needsUpdate = true; }); });
        const pulse = (t % 1.6) / 1.6; fring.scale.setScalar(1 + pulse * 2.4); fring.material.opacity = 0.8 * (1 - pulse); fl.intensity = 1.6 + Math.sin(t * 8) * 0.6;
        Object.values(markers).forEach(o => { if (o.ring.visible) o.ring.rotation.z = t; });
      }
      controls.update();
      try { if (composer) composer.render(); else renderer.render(scene, cam); } catch (e) { if (!renderErr) { renderErr = e; console.error("feeder3d: render failed", e && e.stack); } }
      if (mm && (++mm.n % 3 === 0)) drawMini();
      if (opt.onFrame) opt.onFrame(api);
      requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
    return api;
  }
  window.Feeder3D = { create };
})();
