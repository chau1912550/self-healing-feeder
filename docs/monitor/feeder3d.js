/* Monitor 3D view of any test feeder (three.js r128), in the digital-twin style of the Feeder lab
   (skill digital-twin-ui), scaled for feeders up to several thousand lines:
   - the conductors of each zone are merged into one mesh (one draw call per zone, recoloured by state);
   - poles, buildings, windows, switches, regulators, transformers and capacitors are InstancedMesh.
   Input: one feeder from ../study/feeder_maps.json and its entry in ../study/feeder_details.json
   (both written from results/feeders/ by scripts/export_feeder_maps.py and export_feeder_details.py).
   The town (buildings beside load points, streets, hills, trees, birds, stars) is illustration: the test
   feeders have no real location. Only the line layout, phases, device kinds, load kW and zones are data. */
(function () {
  "use strict";
  const LIBS = [
    "https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js",
    "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js",
    "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/utils/BufferGeometryUtils.js",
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
    const T = THREE, F = opt.feeder, DT = opt.details || {}, th = THEMES[opt.theme] || THEMES.night, PAL = th.pal, reduce = !!opt.reduceMotion;
    const B = F.buses, E = F.edges, Z = F.zones;
    const big = E.length > 1500;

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
    renderer.setPixelRatio(Math.min(2, devicePixelRatio || 1));
    renderer.outputEncoding = T.LinearEncoding;
    renderer.shadowMap.enabled = opt.theme === "day" && !big;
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
    const poles = [], perZone = {}, devs = { S: [], R: [], T: [] };
    E.forEach(([a, b], k) => {
      const A = W(a), Bv = W(b), d = Bv.clone().sub(A), L = d.length(); if (L < 0.5) return;
      const ang = Math.atan2(d.x, d.z), ph = phs[k] || 3, z = zoneName(k) || zoneOfBus(b) || zoneOfBus(a) || "_";
      const nSpan = big ? 1 : Math.max(1, Math.round(L / 55));
      for (let s = 0; s < nSpan; s++) poles.push([A.clone().lerp(Bv, s / nSpan), ang, big ? [0.6, 1, 0.6] : 1]);
      const r0 = (big ? 1.0 : 0.6) + (big ? 0.25 : 0.18) * ph;
      const cyl = new T.CylinderGeometry(r0, r0, L, 5, 1, true); cyl.rotateX(Math.PI / 2);
      const m4 = new T.Matrix4().lookAt(A, Bv, new T.Vector3(0, 1, 0)); cyl.applyMatrix4(m4); cyl.translate((A.x + Bv.x) / 2, HP, (A.z + Bv.z) / 2);
      (perZone[z] = perZone[z] || []).push(cyl);
      const kd = kinds[k]; if (kd === "S" || kd === "R" || kd === "T") devs[kd].push([A.clone().lerp(Bv, 0.5).setY(HP + 6), ang, 1]);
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
    const poleGeo = new T.CylinderGeometry(0.9, 1.2, HP, 5); poleGeo.translate(0, HP / 2, 0);
    const armGeo = new T.BoxGeometry(12, 1.1, 1.1); armGeo.translate(0, HP - 2, 0);
    const poleList = poles.length > 6000 ? poles.filter((_, i) => i % Math.ceil(poles.length / 6000) === 0) : poles;
    inst(poleGeo, mat(th.wood), poleList); inst(armGeo, mat(th.wood), poleList);
    inst(new T.BoxGeometry(7, 7, 7), new T.MeshBasicMaterial({ color: PAL.sw }), devs.S);
    inst(new T.CylinderGeometry(4, 4, 9, 8), new T.MeshBasicMaterial({ color: PAL.reg }), devs.R);
    inst(new T.CylinderGeometry(3.2, 3.2, 7, 8), mat(PAL.xf), devs.T);
    const capList = (DT.caps || []).filter(c => B[c[0]]).map(c => [W(c[0]).setY(HP - 6), 0, 1]);
    inst(new T.CylinderGeometry(2.5, 2.5, 8, 6), new T.MeshBasicMaterial({ color: PAL.cap }), capList);

    /* buildings: one per load point, size from its kW (thirds), windows lit while the zone has supply */
    const loads = (DT.loads || []).filter(l => B[l[0]]);
    const kw = loads.map(l => l[1]).sort((p, q) => p - q), q1 = kw[Math.floor(kw.length / 3)] || 0, q2 = kw[Math.floor(2 * kw.length / 3)] || 0;
    const rb = rng(11), bodies = [], bands = [], bandZone = [];
    const scaleB = big ? 0.38 : 1;
    loads.forEach(([bi, k]) => {
      const dims = k <= q1 ? [16, 13, 16] : k <= q2 ? [22, 24, 22] : [28, 50, 28];
      const ang = rb() * Math.PI * 2, off = (big ? 12 : 30) + rb() * (big ? 10 : 22), p = W(bi).add(new T.Vector3(Math.cos(ang) * off, 0, Math.sin(ang) * off));
      const rot = Math.round(rb() * 4) * Math.PI / 2, s = scaleB;
      bodies.push([p.clone().setY(dims[1] * s / 2), rot, [dims[0] * s, dims[1] * s, dims[2] * s]]);
      bands.push([p.clone().setY(dims[1] * s * 0.62), rot, [dims[0] * s + 0.6, 3 * s, dims[2] * s + 0.6]]);
      bandZone.push(zoneOfBus(bi));
    });
    const unit = new T.BoxGeometry(1, 1, 1);
    inst(unit, mat(th.wall), bodies);
    const winMat = new T.MeshStandardMaterial({ color: 0xffffff, emissive: 0xffffff, emissiveIntensity: opt.theme === "day" ? 0.05 : 0.9, roughness: 0.4 });
    const winIM = inst(unit, winMat, bands, () => th.winOn);

    /* trees (decoration) and the substation */
    const trees = [], rt = rng(5);
    for (let i = 0; i < 900 && trees.length < (big ? 260 : 380); i++) { const x = (rt() - 0.5) * 2900, z = (rt() - 0.5) * 2300, y = hAt(x, z); if (y > 260) continue; if (Math.hypot(x / 1.25, z) < RAD * (big ? 1.0 : 0.85) && (big || rt() < 0.85)) continue; trees.push([new T.Vector3(x, y, z), rt() * 6, 0.7 + rt() * 0.8]); }
    const leaf = new T.ConeGeometry(9, 26, 6); leaf.translate(0, 22, 0); const trunk = new T.CylinderGeometry(1.2, 1.6, 10, 5); trunk.translate(0, 5, 0);
    inst(leaf, mat(th.leaf), trees); inst(trunk, mat(th.trunk), trees);
    const head = F.head_bus != null ? F.head_bus : 0, s0 = W(head);
    const pad = new T.Mesh(new T.BoxGeometry(80, 2, 60), mat(opt.theme === "day" ? 0xbdbab2 : 0x23262b)); pad.position.copy(s0).setY(1); scene.add(pad);
    const blk = new T.Mesh(new T.BoxGeometry(34, 22, 26), mat(th.roof)); blk.position.copy(s0).setY(12); scene.add(blk);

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
    const birds = [], rbd = rng(9), bMat = new T.MeshBasicMaterial({ color: th.bird, side: T.DoubleSide });
    const wing = new T.BufferGeometry(); wing.setAttribute("position", new T.Float32BufferAttribute([0, 0, 0, 7, 0, 2.5, 0, 0, 5], 3));
    for (let f = 0; f < 3; f++) { const c0 = new T.Vector3((rbd() - 0.5) * 1200, 170 + rbd() * 120, (rbd() - 0.5) * 900), R0 = 160 + rbd() * 220;
      for (let i = 0; i < 8; i++) { const b = new T.Group(), l = new T.Mesh(wing, bMat), rr = new T.Mesh(wing, bMat); rr.scale.x = -1; b.add(l, rr); scene.add(b);
        birds.push({ b, l, rr, c0, R0: R0 + (rbd() - 0.5) * 50, ph: rbd() * 6.28, sp: 0.06 + rbd() * 0.03, dy: (rbd() - 0.5) * 30, fl: rbd() * 6.28 }); } }

    let composer = null;
    if (th.bloom) { composer = new T.EffectComposer(renderer); composer.addPass(new T.RenderPass(scene, cam)); composer.addPass(new T.UnrealBloomPass(new T.Vector2(512, 512), th.bloom[0], th.bloom[1], th.bloom[2])); }
    const resize = () => { const w = container.clientWidth, h = container.clientHeight; if (!w || !h) return; renderer.setSize(w, h); cam.aspect = w / h; cam.updateProjectionMatrix(); if (composer) composer.setSize(w, h); };
    resize(); const ro = new ResizeObserver(resize); ro.observe(container);
    renderer.domElement.addEventListener("webglcontextlost", e => e.preventDefault());

    let fly = null;
    const flyTo = (to, tgt, ms = 900) => { fly = { t0: performance.now(), ms: reduce ? 1 : ms, p0: cam.position.clone(), q0: controls.target.clone(), p1: to, q1: tgt }; };
    const zc = z => { const i = Z.findIndex(x => x.name === z); return new T.Color(ZPAL[(i < 0 ? 0 : i) % ZPAL.length]).lerp(new T.Color(0xffffff), th.wireMix).getHex(); };
    const api = {
      PAL, counts: { lines: E.length, poles: poleList.length, buildings: loads.length, switches: devs.S.length, regulators: devs.R.length, transformers: devs.T.length, caps: capList.length },
      project(key) { const v0 = anchors[key]; if (!v0) return [0, 0, false]; const v = v0.clone().project(cam), w = container.clientWidth, h = container.clientHeight; return [(v.x + 1) / 2 * w, (1 - v.y) / 2 * h, v.z < 1 && Math.abs(v.x) < 1.2 && Math.abs(v.y) < 1.2]; },
      home() { flyTo(HOME.pos.clone(), HOME.tgt.clone()); },
      topDown() { const t = controls.target.clone(); flyTo(t.clone().add(new T.Vector3(0, 2300, 1)), t); },
      flyTo(key) { const a = anchors[key]; if (!a) return; const t = a.clone().setY(0), off = cam.position.clone().sub(controls.target).setLength(big ? 700 : 950); flyTo(t.clone().add(off), t); },
      zoom(f) { const off = cam.position.clone().sub(controls.target).multiplyScalar(f); flyTo(controls.target.clone().add(off), controls.target.clone(), 400); },
      /* state(zone) -> "live" | "dark" | "iso" | "tie"; layer "state" or "zone" */
      setZones(state, layer) {
        Object.entries(wires).forEach(([z, w]) => { const s = state ? state(z) : "live";
          const c = s === "dark" ? PAL.dark : s === "iso" ? PAL.iso : s === "tie" ? PAL.tie : layer === "zone" ? zc(z) : new T.Color(PAL.live).lerp(new T.Color(zc(z)), 0.35).getHex();
          w.m.color.setHex(layer === "zone" && s === "live" ? zc(z) : c); w.m.opacity = s === "dark" ? (opt.theme === "day" ? 0.8 : 0.45) : 0.95; });
        if (winIM) { bandZone.forEach((z, i) => { const s = state ? state(z) : "live"; winIM.setColorAt(i, new T.Color(s === "live" || s === "tie" ? th.winOn : th.winOff)); }); winIM.instanceColor.needsUpdate = true; }
      },
      setSelected(z) { Object.entries(markers).forEach(([k, o]) => { o.ring.visible = k === z; o.m.material.color.setHex(k === z ? PAL.accent : th.mark); }); },
      setAlert(busName) { const i = busName != null ? busIdx[busName] : undefined; alertG.forEach(o => { o.visible = i != null; }); if (i == null) { delete anchors.alert; return; }
        const p = W(i); core.position.copy(p).setY(HP); fl.position.copy(core.position); fring.position.copy(p).setY(1.5); beam.position.copy(p).setY(130); anchors.alert = p.clone().setY(HP + 40); },
      dispose() { stopped = true; ro.disconnect(); scene.traverse(o => { if (o.geometry) o.geometry.dispose(); }); renderer.dispose(); renderer.forceContextLoss(); renderer.domElement.remove(); },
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
    const t0 = performance.now(); let stopped = false;
    const frame = now => {
      if (stopped) return; const t = (now - t0) / 1000;
      if (!container.clientWidth) { requestAnimationFrame(frame); return; }   // panel parked off-screen: draw nothing
      if (fly) { const u = Math.min(1, (now - fly.t0) / fly.ms), e = 1 - Math.pow(1 - u, 3); cam.position.lerpVectors(fly.p0, fly.p1, e); controls.target.lerpVectors(fly.q0, fly.q1, e); if (u >= 1) fly = null; }
      if (!reduce) {
        birds.forEach(o => { const a = o.ph + t * o.sp * 6.28 / 6; o.b.position.set(o.c0.x + Math.cos(a) * o.R0, o.c0.y + o.dy + Math.sin(t * 0.7 + o.ph) * 6, o.c0.z + Math.sin(a) * o.R0); o.b.rotation.y = -a; const w = Math.sin(t * 9 + o.fl) * 0.6; o.l.rotation.z = w; o.rr.rotation.z = -w; });
        const pulse = (t % 1.6) / 1.6; fring.scale.setScalar(1 + pulse * 2.4); fring.material.opacity = 0.8 * (1 - pulse); fl.intensity = 1.6 + Math.sin(t * 8) * 0.6;
        Object.values(markers).forEach(o => { if (o.ring.visible) o.ring.rotation.z = t; });
      }
      controls.update(); if (composer) composer.render(); else renderer.render(scene, cam);
      if (mm && (++mm.n % 3 === 0)) drawMini();
      if (opt.onFrame) opt.onFrame(api);
      requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
    return api;
  }
  window.Feeder3D = { create };
})();
