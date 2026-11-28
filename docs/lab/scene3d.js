/* Feeder lab 3D scene (three.js r128). Draws the IEEE 123-bus feeder from ../monitor/data.json as a small
   illustrative town: wood poles and glowing conductors along every line, one building per load point (the
   building kind and size follow the load's kW), the substation, switch markers and tie switches, the fault, and
   decorative scenery (streets under the lines, trees, a ring of hills, birds, stars). Building, pole and tree
   models come from Autodesk Fusion (mech/fusion/lab_assets.py -> docs/models/lab/*.stl).
   The scenery is decoration: the feeder has no real location. Only the line layout, the load kW and the
   study's results (passed in by lab.js) are data. The page drives the scene through the returned API. */
(function () {
  "use strict";
  const LIBS = [
    "https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js",
    "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js",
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
  const loadAll = async () => { for (const u of LIBS) await loadJs(u); };

  const THEMES = {
    night: { bg: 0x07080a, fog: [0x07080a, 2600, 7600], ground: 0x0e1013, street: 0x17191d, hill: [0x101215, 0x1a1d22, 0x262a31],
      wall: 0x2b2d33, roof: 0x1f2126, trim: 0x3a3c43, winOn: 0xffcf72, winOff: 0x121316, wood: 0x3a3029, ins: 0x9aa3ad, leaf: 0x18261c, trunk: 0x2a2018,
      amb: 0.35, sun: 0.35, sunCol: 0x8fa6ff, bloom: [1.0, 0.55, 0.12], stars: true, wireMix: 0.5, bird: 0x9aa0a8, mark: 0xecebe6, grid: 0.035, winGlow: 0.95,
      pal: { bad: 0xff6a5a, ok: 0x5cc28a, warn: 0xe7b04f, accent: 0x8fb3ee, hot: 0xffc861, dark: 0x2a2b2f, wire: 0x4a4943 } },
    day: { bg: 0xcfdfe9, fog: [0xd9e5ec, 3200, 9000], ground: 0xa9b78e, street: 0x7c7f7d, hill: [0x7f9668, 0x6b7d5c, 0xe4e8ec],
      wall: 0xe3ddd2, roof: 0xa55a43, trim: 0xc9c2b5, winOn: 0x6f8aa3, winOff: 0x2f3338, wood: 0x6b4f37, ins: 0xd8dde2, leaf: 0x4f7a3c, trunk: 0x5a4330,
      amb: 0.75, sun: 1.0, sunCol: 0xfff3dd, bloom: null, stars: false, wireMix: 0.0, bird: 0x2a2c30, mark: 0x1f4e9c, grid: 0.08, winGlow: 0.08,
      pal: { bad: 0xc0392b, ok: 0x2c7a4b, warn: 0xb7791f, accent: 0x1f4e9c, hot: 0xd9822b, dark: 0x8a8a86, wire: 0x9a9a96 } },
    blueprint: { bg: 0x071325, fog: [0x071325, 2600, 7600], ground: 0x0a1d38, street: 0x0f2a4f, hill: [0x0c2344, 0x103059, 0x1a4a85],
      wall: 0x0f2b52, roof: 0x123566, trim: 0x174179, winOn: 0x9fd2ff, winOff: 0x0b1f3a, wood: 0x2a5d9c, ins: 0x9fd2ff, leaf: 0x113a5c, trunk: 0x1a3d66,
      amb: 0.6, sun: 0.4, sunCol: 0x9fc6ff, bloom: [0.9, 0.5, 0.15], stars: false, wireMix: 0.0, bird: 0x9fd2ff, mark: 0xd6ecff, grid: 0.06, winGlow: 0.9, edges: 0x6fb0ff,
      pal: { bad: 0xff6a5a, ok: 0x5cf2b0, warn: 0xffd166, accent: 0x9fd2ff, hot: 0xffd166, dark: 0x16345e, wire: 0x2c5a9a } },
  };

  const rng = seed => () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  function noise2(seed) {
    const r = rng(seed), P = new Float32Array(512);
    for (let i = 0; i < 512; i++) P[i] = r();
    const h = (x, y) => P[((x * 73856093) ^ (y * 19349663)) & 511];
    const s = t => t * t * (3 - 2 * t);
    return (x, y) => { const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi;
      const a = h(xi, yi), b = h(xi + 1, yi), c = h(xi, yi + 1), d = h(xi + 1, yi + 1), u = s(xf), v = s(yf);
      return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v; };
  }

  async function create(container, opt) {
    if (!window.THREE || !THREE.EffectComposer) await loadAll();
    const T = THREE, G = opt.geo, th = THEMES[opt.theme] || THEMES.night, PAL = th.pal;
    const YF = 4300, K = 0.25, E = 2.6;                    // feeder units -> metres; buildings and poles drawn larger to read
    const P = b => { const c = G.buses[b]; return c ? [c[0], YF - c[1]] : null; };
    const SRC = [G.source[1] - 40, YF - G.source[2]];
    const PB = b => (b === "150" || b === "150r") ? SRC : (P(b) || P(String(b).replace(/[rs]$/, "")) || SRC);
    const all = Object.keys(G.buses).map(P).filter(Boolean);
    const cx = all.reduce((s, p) => s + p[0], 0) / all.length, cy = all.reduce((s, p) => s + p[1], 0) / all.length;
    const W = p => new T.Vector3((p[0] - cx) * K, 0, (p[1] - cy) * K);
    const ZC = {}; G.zones.forEach(z => { ZC[z.name] = z.color; });
    const zoneOf = b => G.bus_zone[b] || G.bus_zone[String(b).replace(/[rs]$/, "")];
    const reduce = !!opt.reduceMotion;

    const renderer = new T.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(2, devicePixelRatio || 1));
    renderer.outputEncoding = T.LinearEncoding;          // theme colours are given as they should look on screen
    renderer.shadowMap.enabled = opt.theme === "day";
    container.appendChild(renderer.domElement);
    const scene = new T.Scene();
    scene.background = new T.Color(th.bg);
    scene.fog = new T.Fog(th.fog[0], th.fog[1], th.fog[2]);
    const cam = new T.PerspectiveCamera(36, 1, 5, 20000);
    const HOME = { pos: new T.Vector3(560, 1180, 1720), tgt: new T.Vector3(70, 0, 60) };
    cam.position.copy(HOME.pos);
    const controls = new T.OrbitControls(cam, renderer.domElement);
    controls.target.copy(HOME.tgt); controls.enableDamping = true; controls.maxPolarAngle = 1.38; controls.minDistance = 90; controls.maxDistance = 4200;
    controls.update();
    scene.add(new T.HemisphereLight(0xffffff, th.ground, th.amb));
    const sun = new T.DirectionalLight(th.sunCol, th.sun); sun.position.set(-900, 1400, 600); scene.add(sun);
    if (renderer.shadowMap.enabled) { sun.castShadow = true; Object.assign(sun.shadow.camera, { left: -1100, right: 1100, top: 900, bottom: -900, far: 4000 }); sun.shadow.mapSize.set(2048, 2048); }
    const mat = (c, o = {}) => new T.MeshStandardMaterial(Object.assign({ color: c, roughness: 0.85, metalness: 0.05, flatShading: true }, o));

    /* ground and hills: flat inside the service area, rising to a ring of hills outside it */
    const n = noise2(7), RAD = 980;
    const hAt = (x, z) => { const r = Math.hypot(x / 1.25, z), t = Math.max(0, Math.min(1, (r - RAD) / 900)); const f = n(x / 420, z / 420) * 0.6 + n(x / 160, z / 160) * 0.3 + n(x / 60, z / 60) * 0.1; return t * t * (180 + 520 * f); };
    const gGeo = new T.PlaneGeometry(9000, 9000, 220, 220); gGeo.rotateX(-Math.PI / 2);
    const pos = gGeo.attributes.position, cols = [];
    const cA = new T.Color(th.hill[0]), cB = new T.Color(th.hill[1]), cC = new T.Color(th.hill[2]), cG = new T.Color(th.ground);
    for (let i = 0; i < pos.count; i++) {
      const h = hAt(pos.getX(i), pos.getZ(i)); pos.setY(i, h);
      const c = h < 4 ? cG : h < 160 ? cA.clone().lerp(cB, h / 160) : cB.clone().lerp(cC, Math.min(1, (h - 160) / 260));
      cols.push(c.r, c.g, c.b);
    }
    gGeo.setAttribute("color", new T.Float32BufferAttribute(cols, 3)); gGeo.computeVertexNormals();
    const ground = new T.Mesh(gGeo, mat(0xffffff, { vertexColors: true })); ground.receiveShadow = true; scene.add(ground);
    if (th.edges) scene.add(new T.LineSegments(new T.WireframeGeometry(gGeo), new T.LineBasicMaterial({ color: th.edges, transparent: true, opacity: 0.07 })));
    const grid = new T.GridHelper(2600, 52, 0xffffff, 0xffffff); grid.material.transparent = true; grid.material.opacity = th.grid; grid.position.y = 0.3; scene.add(grid);
    if (th.stars) { const sg = new T.BufferGeometry(), sp = [], r = rng(3); for (let i = 0; i < 1400; i++) { const a = r() * Math.PI * 2, e = 0.08 + r() * 1.2, R = 7000; sp.push(R * Math.cos(e) * Math.cos(a), R * Math.sin(e), R * Math.cos(e) * Math.sin(a)); }
      sg.setAttribute("position", new T.Float32BufferAttribute(sp, 3)); scene.add(new T.Points(sg, new T.PointsMaterial({ color: 0xcfd6e6, size: 2, sizeAttenuation: false, fog: false }))); }

    /* Fusion parts: every role STL, centred on its footprint and scaled to its real size */
    const man = await fetch(opt.models + "manifest.json").then(r => r.json());
    const stl = new T.STLLoader(), parts = {};
    await Promise.all(Object.entries(man.parts).map(async ([name, p]) => {
      const geos = {};
      await Promise.all(Object.entries(p.roles).map(async ([role, f]) => { geos[role] = await new Promise((res, rej) => stl.load(opt.models + f, res, undefined, rej)); }));
      const box = new T.Box3(); Object.values(geos).forEach(g => { g.computeBoundingBox(); box.union(g.boundingBox); });
      const s = p.size_m[2] / (box.max.z - box.min.z), c = box.getCenter(new T.Vector3());
      Object.values(geos).forEach(g => { g.translate(-c.x, -c.y, -box.min.z); g.scale(s, s, s); g.rotateX(-Math.PI / 2); g.computeVertexNormals(); });
      parts[name] = geos;
    }));
    const roleMat = {
      wall: mat(th.wall), roof: mat(th.roof), trim: mat(th.trim), wood: mat(th.wood), ins: mat(th.ins, { roughness: 0.4 }), leaf: mat(th.leaf), trunk: mat(th.trunk),
      winOn: mat(th.winOn, { emissive: th.winOn, emissiveIntensity: th.winGlow, roughness: 0.3 }), winOff: mat(th.winOff, { roughness: 0.5 }),
    };
    const edgeMat = th.edges ? new T.LineBasicMaterial({ color: th.edges, transparent: true, opacity: 0.55 }) : null;
    function place(name, at, rotY, scale) {
      const g = new T.Group(); let win = null;
      Object.entries(parts[name]).forEach(([role, geo]) => {
        const m = new T.Mesh(geo, role === "win" ? roleMat.winOn : roleMat[role]); m.castShadow = m.receiveShadow = renderer.shadowMap.enabled; g.add(m);
        if (edgeMat && role !== "win") g.add(new T.LineSegments(new T.EdgesGeometry(geo, 30), edgeMat));
        if (role === "win") win = m;
      });
      g.position.copy(at); g.rotation.y = rotY; g.scale.setScalar(scale); scene.add(g); return { g, win };
    }
    function instanced(name, list, scale) {
      Object.entries(parts[name]).forEach(([role, geo]) => {
        const im = new T.InstancedMesh(geo, roleMat[role], list.length), m4 = new T.Matrix4(), q = new T.Quaternion(), sc = new T.Vector3();
        list.forEach(([p, r, s2], i) => { q.setFromAxisAngle(new T.Vector3(0, 1, 0), r); sc.setScalar(scale * (s2 || 1)); m4.compose(p, q, sc); im.setMatrixAt(i, m4); });
        im.castShadow = renderer.shadowMap.enabled; scene.add(im);
      });
    }

    /* streets under the lines, poles along them, a conductor tube per line section */
    const HP = 11.3 * E, poles = [], wires = [];
    const streetMat = new T.MeshStandardMaterial({ color: th.street, roughness: 1 });
    G.edges.forEach(([u, v, z, ph]) => {
      const a = W(PB(u)), b = W(PB(v)), d = b.clone().sub(a), L = d.length(); if (L < 1) return;
      const ang = Math.atan2(d.x, d.z);
      const sg = new T.PlaneGeometry(ph === 3 ? 14 : 9, L + 6); sg.rotateX(-Math.PI / 2);
      const st = new T.Mesh(sg, streetMat); st.rotation.y = ang; st.position.copy(a.clone().add(b).multiplyScalar(0.5)).setY(0.6); st.receiveShadow = true; scene.add(st);
      const nSpan = Math.max(1, Math.round(L / 55));
      for (let k = 0; k < nSpan; k++) poles.push([a.clone().lerp(b, k / nSpan), ang]);   // crossarm across the line
      const r0 = ph === 3 ? 1.1 : ph === 2 ? 0.95 : 0.8;
      const m = new T.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.85 });
      const tube = new T.Mesh(new T.CylinderGeometry(1, 1, L, 6, 1, true), m);
      tube.position.copy(a.clone().add(b).multiplyScalar(0.5)).setY(HP); tube.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), d.clone().normalize());
      tube.scale.set(r0, 1, r0); scene.add(tube);
      wires.push({ z, ph, r0, m, tube });
    });
    instanced("pole", poles, E);

    /* tie switches: dashed when open, a solid green line when closed */
    const ties = {};
    G.ties.forEach(([name, b1, b2]) => {
      const a = P(b1); if (!a) return;
      const pa = W(a).setY(HP), pb = W(b2 ? P(b2) : [5960, YF - 2100]).setY(HP);
      const g = new T.BufferGeometry().setFromPoints([pa, pb]);
      const dash = new T.Line(g, new T.LineDashedMaterial({ color: 0x9a9a9a, dashSize: 10, gapSize: 8, transparent: true, opacity: 0.6 })); dash.computeLineDistances(); scene.add(dash);
      const d = pb.clone().sub(pa), L = d.length();
      const on = new T.Mesh(new T.CylinderGeometry(1.6, 1.6, L, 6, 1, true), new T.MeshBasicMaterial({ color: PAL.ok })); on.position.copy(pa.clone().add(pb).multiplyScalar(0.5));
      on.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), d.normalize()); on.visible = false; scene.add(on);
      ties[name] = { dash, on, mid: pa.clone().add(pb).multiplyScalar(0.5).setY(HP + 20) };
    });

    /* buildings: one per load point, kind from its kW, set back from the line it hangs on */
    const kinds = kw => kw <= 20 ? "house" : kw <= 40 ? null : kw <= 140 ? "office" : "factory";
    const r = rng(11), built = [];
    Object.entries(G.loads).forEach(([bus, kw], i) => {
      const p = PB(bus); if (!p) return;
      const kind = kinds(kw) || (i % 3 === 0 ? "shop" : "apartment");
      const ang = r() * Math.PI * 2, off = 34 + r() * 26, at = W(p).add(new T.Vector3(Math.cos(ang) * off, 0, Math.sin(ang) * off));
      const o = place(kind, at, Math.round(r() * 4) * Math.PI / 2, kind === "office" || kind === "factory" ? 1.6 : 2.2);
      built.push({ bus, kw, kind, zone: zoneOf(bus), ...o });
    });

    /* trees (decoration) */
    const trees = []; const rt = rng(5);
    for (let i = 0; i < 900 && trees.length < 420; i++) {
      const x = (rt() - 0.5) * 2600, z = (rt() - 0.5) * 2000;
      if (built.some(b => Math.hypot(b.g.position.x - x, b.g.position.z - z) < 40)) continue;
      const y = hAt(x, z); if (y > 260) continue;
      trees.push([new T.Vector3(x, y, z), rt() * 6, 0.7 + rt() * 0.8]);
    }
    instanced("tree", trees, E * 1.4);

    /* substation */
    const sub = W(SRC);
    const subPad = new T.Mesh(new T.BoxGeometry(110, 2, 80), mat(opt.theme === "day" ? 0xbdbab2 : 0x23262b)); subPad.position.copy(sub).setY(1); scene.add(subPad);
    try {
      const gl = await new Promise((res, rej) => new T.GLTFLoader().load(opt.models.replace(/lab\/$/, "") + "substation.glb", res, undefined, rej));
      const o = gl.scene, bb = new T.Box3().setFromObject(o), sz = bb.getSize(new T.Vector3()), s = 70 / Math.max(sz.x, sz.z);
      o.scale.setScalar(s); o.position.copy(sub).setY(2 - bb.min.y * s); scene.add(o);
    } catch (e) { /* the pad alone marks the substation */ }

    /* switch markers (pickable), the bars of the current layer, labels anchors */
    const anchors = { src: sub.clone().setY(70) }, markers = {}, bars = {}, pickables = [];
    G.devices.forEach(([d, , x, y]) => {
      const p = W([x, YF - y]);
      const m = new T.Mesh(new T.OctahedronGeometry(8), new T.MeshBasicMaterial({ color: th.mark })); m.position.copy(p).setY(HP + 24); m.userData.key = d; scene.add(m);
      const ring = new T.Mesh(new T.TorusGeometry(13, 1.2, 6, 24), new T.MeshBasicMaterial({ color: PAL.accent })); ring.rotation.x = Math.PI / 2; ring.position.copy(m.position); ring.visible = false; scene.add(ring);
      const stem = new T.Mesh(new T.CylinderGeometry(0.5, 0.5, 24, 4), new T.MeshBasicMaterial({ color: 0x9a9a9a, transparent: true, opacity: 0.5 })); stem.position.copy(p).setY(HP + 12); scene.add(stem);
      const bar = new T.Mesh(new T.CylinderGeometry(4.5, 4.5, 1, 16), new T.MeshBasicMaterial({ color: PAL.accent, transparent: true, opacity: 0.42 })); bar.position.copy(p); bar.visible = false; scene.add(bar);
      markers[d] = { m, ring }; bars[d] = bar; pickables.push(m);
      anchors[d] = m.position.clone().setY(HP + 36);
    });

    /* the fault: a red core, a light, a pulsing ring and a beam; and the fault-current flow along its path */
    const core = new T.Mesh(new T.SphereGeometry(9, 16, 12), new T.MeshBasicMaterial({ color: PAL.bad })); core.userData.key = "fault"; scene.add(core); pickables.push(core);
    const fl = new T.PointLight(PAL.bad, 2.2, 420, 2); scene.add(fl);
    const fring = new T.Mesh(new T.RingGeometry(30, 36, 48), new T.MeshBasicMaterial({ color: PAL.bad, transparent: true, opacity: 0.8, side: T.DoubleSide })); fring.rotation.x = -Math.PI / 2; scene.add(fring);
    const beam = new T.Mesh(new T.CylinderGeometry(1.4, 1.4, 260, 8, 1, true), new T.MeshBasicMaterial({ color: PAL.bad, transparent: true, opacity: 0.45 })); scene.add(beam);
    const faultGroup = [core, fl, fring, beam];
    const flowDots = []; const dotGeo = new T.SphereGeometry(3.2, 8, 6), dotMat = new T.MeshBasicMaterial({ color: PAL.bad });
    for (let i = 0; i < 46; i++) { const s = new T.Mesh(dotGeo, dotMat); s.visible = false; scene.add(s); flowDots.push(s); }
    let flowPts = null, flowLen = 0;

    /* birds (decoration) */
    const birds = [], rb = rng(9), bMat = new T.MeshBasicMaterial({ color: th.bird, side: T.DoubleSide });
    const wing = new T.BufferGeometry(); wing.setAttribute("position", new T.Float32BufferAttribute([0, 0, 0, 7, 0, 2.5, 0, 0, 5], 3));
    for (let f = 0; f < 3; f++) {
      const c0 = new T.Vector3((rb() - 0.5) * 1200, 160 + rb() * 120, (rb() - 0.5) * 900), R0 = 160 + rb() * 220;
      for (let i = 0; i < 9; i++) {
        const b = new T.Group(), l = new T.Mesh(wing, bMat), rr = new T.Mesh(wing, bMat); rr.scale.x = -1; b.add(l, rr); scene.add(b);
        birds.push({ b, l, rr, c0, R0: R0 + (rb() - 0.5) * 50, ph: rb() * 6.28, sp: 0.06 + rb() * 0.03, dy: (rb() - 0.5) * 30, fl: rb() * 6.28 });
      }
    }

    let composer = null;
    if (th.bloom) {
      composer = new T.EffectComposer(renderer);
      composer.addPass(new T.RenderPass(scene, cam));
      composer.addPass(new T.UnrealBloomPass(new T.Vector2(512, 512), th.bloom[0], th.bloom[1], th.bloom[2]));
    }
    const resize = () => { const w = container.clientWidth, h = container.clientHeight; if (!w || !h) return; renderer.setSize(w, h); cam.aspect = w / h; cam.updateProjectionMatrix(); if (composer) composer.setSize(w, h); };
    resize(); new ResizeObserver(resize).observe(container);

    /* camera moves */
    let fly = null;
    const flyTo = (to, tgt, ms = 900) => { fly = { t0: performance.now(), ms: reduce ? 1 : ms, p0: cam.position.clone(), q0: controls.target.clone(), p1: to, q1: tgt }; };
    const api = {
      PAL, counts: { poles: poles.length, buildings: built.length, trees: trees.length, birds: birds.length },
      project(key) {
        const v0 = anchors[key]; if (!v0) return [0, 0, false];
        const v = v0.clone().project(cam), w = container.clientWidth, h = container.clientHeight;
        return [(v.x + 1) / 2 * w, (1 - v.y) / 2 * h, v.z < 1 && Math.abs(v.x) < 1.2 && Math.abs(v.y) < 1.2];
      },
      home() { flyTo(HOME.pos.clone(), HOME.tgt.clone()); },
      topDown() { const t = controls.target.clone(); flyTo(t.clone().add(new T.Vector3(0, 2300, 1)), t); },
      flyTo(key) { const a = anchors[key]; if (!a) return; const t = a.clone().setY(0), off = cam.position.clone().sub(controls.target).setLength(950); flyTo(t.clone().add(off), t); },
      zoom(f) { const off = cam.position.clone().sub(controls.target).multiplyScalar(f); flyTo(controls.target.clone().add(off), controls.target.clone(), 400); },
      /* fn(zone, phases) -> [hexColour, opacity, widthScale] */
      setWires(fn) { wires.forEach(w => { const [c, o, s] = fn(w.z, w.ph); w.m.color.setHex(c); w.m.opacity = o; const k = w.r0 * (s || 1); w.tube.scale.set(k, 1, k); }); },
      zoneColour(z, mix) { const c = new T.Color(z ? ZC[z] : "#9a9a9a"); return c.lerp(new T.Color(0xffffff), mix == null ? th.wireMix : mix).getHex(); },
      /* fn(dev) -> {colour, sel} */
      setMarkers(fn) { Object.entries(markers).forEach(([d, o]) => { const s = fn(d) || {}; o.m.material.color.setHex(s.colour == null ? th.mark : s.colour); o.ring.visible = !!s.sel; }); },
      setLights(fn) { built.forEach(b => { if (b.win) b.win.material = fn(b.zone) ? roleMat.winOn : roleMat.winOff; }); },
      setTies(fn) { Object.entries(ties).forEach(([n2, t]) => { const on = !!fn(n2); t.on.visible = on; t.dash.visible = !on; }); },
      setBars(vals) { Object.entries(bars).forEach(([d, b]) => { const v = vals && vals[d]; b.visible = v != null; if (v != null) { const h = 8 + 190 * v; b.scale.y = h; b.position.y = h / 2; } }); },
      setFault(bus) {
        const on = bus != null; faultGroup.forEach(o => { o.visible = on; });
        if (!on) return; const p = W(PB(bus));
        core.position.copy(p).setY(HP); fl.position.copy(core.position); fring.position.copy(p).setY(1.5); beam.position.copy(p).setY(130);
        anchors.fault = p.clone().setY(HP + 42);
      },
      setFlow(route) {
        flowPts = route ? route.map(b => W(PB(b)).setY(HP + 2)) : null; flowLen = 0;
        if (flowPts) for (let i = 1; i < flowPts.length; i++) flowLen += flowPts[i].distanceTo(flowPts[i - 1]);
        flowDots.forEach(s => { s.visible = !!flowPts && flowLen > 0; });
      },
      zoneAnchor(z) { return anchors[z]; },
      busKw: built.map(b => [b.zone, b.kw]),
    };
    const along = u => { let d = u * flowLen; for (let i = 1; i < flowPts.length; i++) { const L = flowPts[i].distanceTo(flowPts[i - 1]); if (d <= L) return flowPts[i - 1].clone().lerp(flowPts[i], L ? d / L : 0); d -= L; } return flowPts[flowPts.length - 1].clone(); };

    /* picking: a click (not a drag) on a switch marker or the fault */
    const ray = new T.Raycaster(), ndc = new T.Vector2(); let down = null;
    renderer.domElement.addEventListener("pointerdown", e => { down = [e.clientX, e.clientY]; });
    renderer.domElement.addEventListener("pointerup", e => {
      if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
      const rc = renderer.domElement.getBoundingClientRect(); ndc.set((e.clientX - rc.left) / rc.width * 2 - 1, -((e.clientY - rc.top) / rc.height) * 2 + 1);
      ray.setFromCamera(ndc, cam); const hit = ray.intersectObjects(pickables.filter(o => o.visible))[0];
      if (opt.onPick) opt.onPick(hit ? hit.object.userData.key : null);
    });
    renderer.domElement.addEventListener("pointermove", e => {
      const rc = renderer.domElement.getBoundingClientRect(); ndc.set((e.clientX - rc.left) / rc.width * 2 - 1, -((e.clientY - rc.top) / rc.height) * 2 + 1);
      ray.setFromCamera(ndc, cam); renderer.domElement.style.cursor = ray.intersectObjects(pickables.filter(o => o.visible)).length ? "pointer" : "grab";
    });

    const t0 = performance.now(); let stopped = false;
    api.dispose = () => { stopped = true; renderer.dispose(); renderer.domElement.remove(); };
    const frame = now => {
      if (stopped) return;
      const t = (now - t0) / 1000;
      if (fly) { const u = Math.min(1, (now - fly.t0) / fly.ms), e = 1 - Math.pow(1 - u, 3); cam.position.lerpVectors(fly.p0, fly.p1, e); controls.target.lerpVectors(fly.q0, fly.q1, e); if (u >= 1) fly = null; }
      if (!reduce) {
        birds.forEach(o => { const a = o.ph + t * o.sp * 6.28 / 6; o.b.position.set(o.c0.x + Math.cos(a) * o.R0, o.c0.y + o.dy + Math.sin(t * 0.7 + o.ph) * 6, o.c0.z + Math.sin(a) * o.R0);
          o.b.rotation.y = -a; const w = Math.sin(t * 9 + o.fl) * 0.6; o.l.rotation.z = w; o.rr.rotation.z = -w; });
        const pulse = (t % 1.6) / 1.6; fring.scale.setScalar(1 + pulse * 2.4); fring.material.opacity = 0.8 * (1 - pulse); fl.intensity = 1.6 + Math.sin(t * 8) * 0.6;
        Object.values(markers).forEach(o => { if (o.ring.visible) o.ring.rotation.z = t; });
      }
      if (flowPts && flowLen > 0) flowDots.forEach((s, i) => { s.position.copy(along(((reduce ? 0 : t * 0.35) + i / flowDots.length) % 1)); });
      controls.update();
      if (composer) composer.render(); else renderer.render(scene, cam);
      if (opt.onFrame) opt.onFrame(api);
      requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
    return api;
  }
  window.LabScene = { create };
})();
