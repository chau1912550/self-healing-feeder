/* Every test feeder: 2D map, 3D view and zone one-line diagram.
 * Drawing data: feeder_maps.json, copied by scripts/build_study_site.py from results/feeders/feeder_maps.json
 * (written by scripts/export_feeder_maps.py from the official OpenDSS models). Loaded when the figure is near. */
(() => {
  "use strict";
  const box = document.getElementById("fig-feeders");
  if (!box) return;
  const root = document.documentElement;
  const tr = (en, vi) => (root.lang === "vi" ? vi : en);
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const nf = x => Math.round(x).toLocaleString("en-US");
  const PAL = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
               "#393b79", "#ad494a", "#637939", "#8c6d31", "#7b4173", "#3182bd", "#e6550d", "#31a354"];
  const sel = box.querySelector("#fm-feeder"), stage = box.querySelector("#fm-stage"), legend = box.querySelector("#fm-legend"),
        info = box.querySelector("#fm-info"), modes = [...box.querySelectorAll("[data-fm-mode]")];
  let DATA = null, cur = null, mode = "map", three = null;

  const load = () => DATA ? Promise.resolve(DATA)
    : fetch(box.dataset.src || "feeder_maps.json").then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }).then(d => (DATA = d));

  const zoneColor = i => i < 0 ? "var(--rule)" : PAL[i % PAL.length];
  // colours come from CSS variables on the figure, so the same script works on the paper and on the run report
  const cssColor = c => c.startsWith("var(") ? getComputedStyle(box).getPropertyValue(c.slice(4, -1)).trim() || "#999" : c;

  function drawLegend(f) {
    legend.innerHTML = f.zones.map((z, i) =>
      `<span class="fm-z"><span class="sw" style="background:${zoneColor(i)}"></span><b>${esc(z.name)}</b> ${nf(z.kw)} kW · ${nf(z.buses)} ${tr("buses", "nút")}</span>`).join("");
    info.innerHTML = tr(
      `<b>${esc(f.label)}</b>: ${nf(f.buses_drawn)} buses drawn, ${f.zones.length} zones, source ${f.root_kv_ll} kV, ${f.hz} Hz. Position source: ${esc(f.layout)}.`,
      `<b>${esc(f.label)}</b>: vẽ ${nf(f.buses_drawn)} nút, ${f.zones.length} vùng, nguồn ${f.root_kv_ll} kV, ${f.hz} Hz. Nguồn tọa độ: ${f.layout.startsWith("bus coordinates;") ? "tọa độ nút của mô hình; nút không có tọa độ được vẽ tại nút phía trên gần nhất" : f.layout === "bus coordinates" ? "tọa độ nút của mô hình" : "bố cục dạng cây"}.`);
  }

  function drawMap(f) {
    stage.innerHTML = "";
    const cv = document.createElement("canvas");
    cv.setAttribute("role", "img");
    cv.setAttribute("aria-label", tr(`Map of ${f.label} coloured by zone`, `Bản đồ ${f.label} tô màu theo vùng`));
    stage.appendChild(cv);
    const W = stage.clientWidth || 700, H = Math.round(Math.min(560, Math.max(320, W * 0.62))), dpr = window.devicePixelRatio || 1;
    cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + "px"; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.scale(dpr, dpr);
    const xs = f.buses.map(b => b[1]), ys = f.buses.map(b => b[2]);
    const minx = Math.min(...xs), maxx = Math.max(...xs), miny = Math.min(...ys), maxy = Math.max(...ys);
    const s = Math.min((W - 30) / ((maxx - minx) || 1), (H - 30) / ((maxy - miny) || 1));
    const ox = (W - s * (maxx - minx)) / 2, oy = (H - s * (maxy - miny)) / 2;
    const P = b => [ox + s * (b[1] - minx), H - (oy + s * (b[2] - miny))];
    const lw = f.buses.length > 2000 ? 0.8 : f.buses.length > 300 ? 1.2 : 2.2;
    const byZone = {};
    f.edges.forEach(e => (byZone[e[2]] = byZone[e[2]] || []).push(e));
    Object.entries(byZone).forEach(([z, es]) => {
      g.strokeStyle = cssColor(zoneColor(+z)); g.lineWidth = lw; g.beginPath();
      es.forEach(([a, b]) => { const p = P(f.buses[a]), q = P(f.buses[b]); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]); });
      g.stroke();
    });
    // switching devices: a square at the first bus of each zone
    f.zones.forEach((z, i) => {
      if (z.start == null) return;
      const p = P(f.buses[z.start]);
      g.fillStyle = cssColor(zoneColor(i)); g.strokeStyle = cssColor("var(--fg)"); g.lineWidth = 1.2;
      g.fillRect(p[0] - 5, p[1] - 5, 10, 10); g.strokeRect(p[0] - 5, p[1] - 5, 10, 10);
      g.fillStyle = cssColor("var(--fg)"); g.font = "600 11px system-ui, sans-serif"; g.fillText(z.name, p[0] + 7, p[1] - 6);
    });
    const r = f.buses.find(b => b[0] === f.root);
    if (r) { const p = P(r); g.fillStyle = cssColor("var(--st-fault)"); g.beginPath(); g.arc(p[0], p[1], 6, 0, 7); g.fill(); }
  }

  function drawOneLine(f) {
    // radial single-line diagram at zone level: source on top, one row per zone in depth-first order,
    // each zone hanging from its parent through its switching device (square)
    const kids = {}; f.zones.forEach(z => (kids[z.parent || "__src"] = kids[z.parent || "__src"] || []).push(z.name));
    const zi = Object.fromEntries(f.zones.map((z, i) => [z.name, i]));
    const rows = [], depthOf = {};
    const walk = (n, d) => { rows.push(n); depthOf[n] = d; (kids[n] || []).forEach(k => walk(k, d + 1)); };
    walk("__src", 0);
    const RH = 34, IX = 30, X0 = 16, Y0 = 18;
    const maxD = Math.max(...Object.values(depthOf));
    const W = X0 + maxD * IX + 360, H = Y0 + rows.length * RH + 6;
    const y = n => Y0 + rows.indexOf(n) * RH, x = n => X0 + depthOf[n] * IX;
    let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(tr(`One-line diagram of ${f.label} by zone`, `Sơ đồ một sợi ${f.label} theo vùng`))}" class="fm-ol">`;
    rows.slice(1).forEach(n => {
      const par = f.zones[zi[n]].parent || "__src", px = x(par) + 7, py = y(par) + 14, cx = x(n), cy = y(n) + 7;
      s += `<path d="M${px} ${py}V${cy}H${cx}" class="fm-wire"/>`;
    });
    s += `<circle cx="${x("__src") + 7}" cy="${y("__src") + 7}" r="7" class="fm-src"/>` +
         `<text x="${x("__src") + 20}" y="${y("__src") + 12}" class="fm-t1">${esc(tr("Source", "Nguồn"))} ${esc(f.root)} · ${f.root_kv_ll} kV · ${f.hz} Hz</text>`;
    rows.slice(1).forEach(n => {
      const z = f.zones[zi[n]], i = zi[n], cx = x(n), cy = y(n);
      s += `<rect x="${cx}" y="${cy}" width="14" height="14" class="fm-sw" style="fill:${zoneColor(i)}"><title>${esc(z.name)} · ${esc(tr("line", "đường dây"))} ${esc(z.line)}</title></rect>` +
           `<text x="${cx + 22}" y="${cy + 11}" class="fm-t1">${esc(z.name)}</text>` +
           `<text x="${cx + 58}" y="${cy + 11}" class="fm-t2">${nf(z.kw)} kW · ${nf(z.buses)} ${esc(tr("buses", "nút"))} · ${z.kv_ll} kV</text>`;
    });
    stage.innerHTML = `<div class="fm-olwrap">${s}</svg></div>`;
  }

  // ---------------------------------------------------------------- 3D
  // Poles, cross-arms, insulators and sagging conductors (one per phase) on a ground plane, with the
  // SolidWorks equipment (docs/models/*.glb) where OpenDSS puts it: substation at the source, a recloser or
  // automatic switch at the head of every zone, pole-top transformers at loads (or at the model's
  // distribution transformers on the large feeders), capacitors and voltage regulators.
  // Equipment positions and phase counts come from feeder_details.json (scripts/export_feeder_details.py).
  const LIBS = {
    three: "https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js",
    orbit: "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js",
    gltf: "https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/loaders/GLTFLoader.js",
  };
  const jsCache = {};
  const loadJs = src => jsCache[src] || (jsCache[src] = new Promise((ok, no) => {
    const sc = document.createElement("script"); sc.src = src; sc.onload = ok; sc.onerror = no; document.head.appendChild(sc);
  }));
  const loadThree = () => (window.THREE ? Promise.resolve() : loadJs(LIBS.three))
    .then(() => Promise.all([THREE.OrbitControls ? 0 : loadJs(LIBS.orbit).catch(() => 0),
                             THREE.GLTFLoader ? 0 : loadJs(LIBS.gltf).catch(() => 0)]))
    .then(() => window.THREE);
  const srcUrl = () => new URL(box.dataset.src || "feeder_maps.json", location.href);
  let DET;   // feeder_details.json, or null when it is missing
  const loadDet = () => DET !== undefined ? Promise.resolve(DET)
    : fetch(srcUrl().href.replace("feeder_maps", "feeder_details")).then(r => r.ok ? r.json() : null).catch(() => null).then(d => (DET = d));
  const TPL = {};
  const WOOD = [0.45, 0.33, 0.20];   // colour of the pole segment inside the pole-mounted SolidWorks models
  const glb = (T, name) => TPL[name] || (TPL[name] = new Promise(ok => {
    if (!T.GLTFLoader) return ok(null);
    new T.GLTFLoader().load(new URL(`../models/${name}.glb`, srcUrl()).href, g => {
      const root = new T.Group();
      g.scene.updateMatrixWorld(true);
      g.scene.traverse(o => {
        if (!o.isMesh) return;
        const c = o.material && o.material.color;
        if (c && Math.abs(c.r - WOOD[0]) + Math.abs(c.g - WOOD[1]) + Math.abs(c.b - WOOD[2]) < .06) return;
        root.add(new T.Mesh(o.geometry.clone().applyMatrix4(o.matrixWorld), o.material));
      });
      ok(root.children.length ? { root, box: new T.Box3().setFromObject(root) } : null);
    }, undefined, () => ok(null));
  }));

  function drawThree(f) {
    stage.innerHTML = `<p class="fm-wait">${esc(tr("Loading 3D…", "Đang tải 3D…"))}</p>`;
    const want = cur;
    loadThree().then(T => Promise.all([T, loadDet(),
      ...["substation", "recloser", "auto_switch", "transformer", "capacitor", "regulator"].map(n => glb(T, n))]))
      .then(([T, det, ...tpl]) => { if (cur === want && mode === "3d") build3d(T, f, det && det.feeders && det.feeders[want], tpl); })
      .catch(() => { stage.innerHTML = `<p class="fm-wait">${esc(tr("3D could not load; the 2D map shows instead.", "Không tải được 3D; hiện bản đồ 2D thay thế."))}</p>`; setTimeout(() => setMode("map"), 1500); });
  }

  function build3d(T, f, d, [tSub, tRec, tSw, tXf, tCap, tReg]) {
    stage.innerHTML = "";
    const wrap = document.createElement("div");
    wrap.style.cssText = "position:relative";
    stage.appendChild(wrap);
    const W = stage.clientWidth || 700, H = Math.round(Math.min(620, Math.max(360, W * 0.66)));
    const ren = new T.WebGLRenderer({ antialias: true });
    ren.setPixelRatio(Math.min(2, window.devicePixelRatio || 1)); ren.setSize(W, H);
    ren.outputEncoding = T.sRGBEncoding;
    ren.domElement.style.cssText = "display:block;max-width:100%;border-radius:6px;touch-action:none";
    ren.domElement.setAttribute("role", "img");
    ren.domElement.setAttribute("aria-label", tr(`3D model of ${f.label}: poles, conductors and equipment; drag to rotate, right-drag to move, scroll to zoom`,
      `Mô hình 3D ${f.label}: cột, dây dẫn và thiết bị; kéo để xoay, chuột phải để dời, cuộn để phóng to`));
    wrap.appendChild(ren.domElement);

    const cv = n => getComputedStyle(box).getPropertyValue(n).trim();   // the paper uses --bg, the report --page
    const bgCss = cv("--bg") || cv("--page") || getComputedStyle(document.body).backgroundColor || "#fbfaf7";
    const bg = new T.Color(); try { bg.setStyle(bgCss); } catch (e) { bg.set("#fbfaf7"); }
    const dark = bg.r + bg.g + bg.b < 1.2;
    ren.setClearColor(bg);
    const scene = new T.Scene();
    const B = f.buses, E = f.edges, N = E.length;
    const xs = B.map(b => b[1]), ys = B.map(b => b[2]);
    const minx = Math.min(...xs), maxx = Math.max(...xs), miny = Math.min(...ys), maxy = Math.max(...ys);
    const cx = (minx + maxx) / 2, cy = (miny + maxy) / 2, ext = Math.max(maxx - minx, maxy - miny, 10);
    const X = i => B[i][1] - cx, Z = i => -(B[i][2] - cy);
    const ok = d && Array.isArray(d.edge_phases) && d.edge_phases.length === N && d.edge_kind.length === N;
    const kind = i => ok ? d.edge_kind[i] : "L";
    const phases = i => ok ? Math.max(1, Math.min(3, d.edge_phases[i] || 1)) : 3;
    const len = E.map(([a, b]) => Math.hypot(B[a][1] - B[b][1], B[a][2] - B[b][2]));
    const spans = len.filter(l => l > 0).sort((p, q) => p - q);
    const Lm = spans.length ? spans[spans.length >> 1] : ext / 20;
    const HP = Math.max(1.2, Math.min(60, Lm * 0.55));          // pole height in drawing units
    const rich = N <= 450, mid = N <= 2600;
    const ARM = HP * 0.55, Y_WIRE = HP * 0.93;
    const mat = c => new T.MeshStandardMaterial({ color: new T.Color(c).convertSRGBToLinear(), roughness: .85, metalness: .05 });

    // ground and light
    const groundCol = dark ? 0x22221f : 0xe9e5d9;
    const ground = new T.Mesh(new T.PlaneGeometry(ext * 1.5, ext * 1.5), mat(groundCol));
    ground.rotation.x = -Math.PI / 2; scene.add(ground);
    const grid = new T.GridHelper(ext * 1.5, 30, dark ? 0x3a3935 : 0xd3cfc2, dark ? 0x2d2c29 : 0xdedad0);
    grid.position.y = 0.02; scene.add(grid);
    scene.add(new T.HemisphereLight(0xffffff, groundCol, dark ? 0.75 : 0.95));
    const sun = new T.DirectionalLight(0xffffff, 0.7); sun.position.set(ext * 0.4, ext * 0.9, ext * 0.25); scene.add(sun);

    // pole positions: every bus on an overhead line, one pole per drawn position
    const dirOf = new Array(B.length).fill(null), maxPh = new Uint8Array(B.length);
    E.forEach(([a, b], i) => {
      const k = kind(i);
      if ((k === "L" || k === "S") && len[i] > 0) {
        const ux = (X(b) - X(a)) / len[i], uz = (Z(b) - Z(a)) / len[i];
        if (dirOf[a] == null) dirOf[a] = [ux, uz];
        if (dirOf[b] == null) dirOf[b] = [ux, uz];
        maxPh[a] = Math.max(maxPh[a], phases(i)); maxPh[b] = Math.max(maxPh[b], phases(i));
      }
    });
    const seen = new Set(), poles = [];
    B.forEach((_, i) => {
      if (dirOf[i] == null) return;
      const key = `${B[i][1]},${B[i][2]}`;
      if (seen.has(key)) return;
      seen.add(key); poles.push(i);
    });
    const m4 = new T.Matrix4(), q = new T.Quaternion(), up = new T.Vector3(0, 1, 0), one = new T.Vector3(1, 1, 1);
    const inst = (geo, material, items) => {        // items: [x, y, z, rotY, sx, sy, sz]
      const im = new T.InstancedMesh(geo, material, items.length);
      items.forEach(([x, y, z, r, sx, sy, sz], i) => {
        q.setFromAxisAngle(up, r || 0);
        m4.compose(new T.Vector3(x, y, z), q, sx ? new T.Vector3(sx, sy, sz) : one);
        im.setMatrixAt(i, m4);
      });
      scene.add(im); return im;
    };
    // rotation that turns a part's local X axis across the line through bus i
    const rotOf = i => { const v = dirOf[i] || [1, 0]; return Math.atan2(v[0], v[1]); };
    const acrossOf = i => { const r = rotOf(i); return [Math.cos(r), -Math.sin(r)]; };
    const wood = mat(dark ? 0x8a6a48 : 0x7a5a3a), steel = mat(dark ? 0x9aa0a6 : 0x8a9096), porcelain = mat(0xd8dde2);
    inst(new T.CylinderGeometry(HP * 0.028, HP * 0.04, HP, rich ? 10 : 6), wood, poles.map(i => [X(i), HP / 2, Z(i)]));
    if (mid) {
      inst(new T.BoxGeometry(1, 1, 1), wood, poles.map(i => {
        const w = maxPh[i] >= 2 ? ARM : ARM * 0.45;
        return [X(i), HP * 0.9, Z(i), rotOf(i), w, HP * 0.05, HP * 0.05];
      }));
    }
    if (rich) {   // insulators at each phase position
      const ins = [];
      poles.forEach(i => {
        const [ax, az] = acrossOf(i), p = maxPh[i];
        const offs = p >= 3 ? [-0.42, 0, 0.42] : p === 2 ? [-0.42, 0.42] : [0];
        offs.forEach(o => ins.push([X(i) + ax * o * ARM, HP * 0.9 + HP * 0.045, Z(i) + az * o * ARM]));
      });
      inst(new T.CylinderGeometry(HP * 0.018, HP * 0.026, HP * 0.07, 8), porcelain, ins);
    }

    // conductors: one sagging wire per phase, coloured by zone; switch spans drawn brighter or darker
    const pts = [], cols = [], col = new T.Color(), segs = rich ? 8 : mid ? 4 : 3;
    E.forEach(([a, b, z], i) => {
      const k = kind(i);
      if (!(k === "L" || k === "S") || len[i] <= 0) return;
      const ux = (X(b) - X(a)) / len[i], uz = (Z(b) - Z(a)) / len[i], px = -uz, pz = ux;
      const p = phases(i), offs = p >= 3 ? [-0.42, 0, 0.42] : p === 2 ? [-0.42, 0.42] : [0];
      const sag = Math.min(len[i] * 0.07, HP * 0.2);
      col.set(cssColor(zoneColor(z))).convertSRGBToLinear();
      if (k === "S") col.offsetHSL(0, 0, dark ? 0.15 : -0.15);
      offs.forEach(o => {
        const ox = px * o * ARM, oz = pz * o * ARM;
        for (let s = 0; s < segs; s++) {
          [s / segs, (s + 1) / segs].forEach(t => {
            pts.push(X(a) + (X(b) - X(a)) * t + ox, Y_WIRE + HP * 0.045 - 4 * sag * t * (1 - t), Z(a) + (Z(b) - Z(a)) * t + oz);
            cols.push(col.r, col.g, col.b);
          });
        }
      });
    });
    const wg = new T.BufferGeometry();
    wg.setAttribute("position", new T.Float32BufferAttribute(pts, 3));
    wg.setAttribute("color", new T.Float32BufferAttribute(cols, 3));
    scene.add(new T.LineSegments(wg, new T.LineBasicMaterial({ vertexColors: true })));

    // equipment from the SolidWorks models, or simple stand-ins when a model did not load
    const place = (tpl, height, x, y, z, rot, fallback) => {
      const g = new T.Group();
      if (tpl) {
        const s = height / ((tpl.box.max.y - tpl.box.min.y) || 1), c = tpl.box.getCenter(new T.Vector3());
        const o = tpl.root.clone(); o.scale.setScalar(s); o.position.set(-s * c.x, -s * tpl.box.min.y, -s * c.z); g.add(o);
      } else g.add(fallback());
      g.position.set(x, y, z); g.rotation.y = rot || 0; scene.add(g); return g;
    };
    const boxOf = (w, h, dpt, c) => () => { const m = new T.Mesh(new T.BoxGeometry(w, h, dpt), mat(c)); m.position.y = h / 2; return m; };
    const can = (r, h, c) => () => { const m = new T.Mesh(new T.CylinderGeometry(r, r, h, 12), mat(c)); m.position.y = h / 2; return m; };
    const instancedModel = (tpl, height, spots, fallback) => {   // many copies (transformers): one InstancedMesh per part
      if (!spots.length) return;
      if (!tpl) { inst(fallback.geo, fallback.mat, spots); return; }
      const s = height / ((tpl.box.max.y - tpl.box.min.y) || 1), c = tpl.box.getCenter(new T.Vector3());
      const off = new T.Matrix4().makeTranslation(-c.x, -tpl.box.min.y, -c.z), sc = new T.Matrix4().makeScale(s, s, s), w = new T.Matrix4();
      tpl.root.children.forEach(mesh => {
        const im = new T.InstancedMesh(mesh.geometry, mesh.material, spots.length);
        spots.forEach(([x, y, z, r], i) => {
          q.setFromAxisAngle(up, r || 0);
          w.compose(new T.Vector3(x, y, z), q, one).multiply(sc).multiply(off);
          im.setMatrixAt(i, w);
        });
        scene.add(im);
      });
    };
    const labels = [];
    const label = (text, x, y, z, color, size) => {
      const fs = 44, cv = document.createElement("canvas"), g = cv.getContext("2d");
      g.font = `600 ${fs}px system-ui, sans-serif`;
      const w = Math.ceil(g.measureText(text).width) + 28;
      cv.width = w; cv.height = fs + 22;
      g.font = `600 ${fs}px system-ui, sans-serif`;
      g.fillStyle = dark ? "rgba(20,20,18,.82)" : "rgba(255,255,255,.88)"; g.fillRect(0, 0, w, fs + 22);
      g.fillStyle = color; g.fillRect(0, 0, 8, fs + 22);
      g.fillStyle = dark ? "#ecebe6" : "#1c1c1a"; g.fillText(text, 16, fs + 2);
      const tex = new T.CanvasTexture(cv); tex.encoding = T.sRGBEncoding;
      const sp = new T.Sprite(new T.SpriteMaterial({ map: tex, depthTest: false, sizeAttenuation: false }));
      sp.scale.set(size * w / (fs + 22), size, 1); sp.position.set(x, y, z); sp.renderOrder = 10;   // same size on screen at any zoom
      scene.add(sp); labels.push(sp); return sp;
    };
    const lab = 0.042;   // label height as a share of the view height

    // substation at the source bus
    const ri = B.findIndex(b => b[0] === f.root);
    if (ri >= 0) {
      place(tSub, HP * 1.25, X(ri) - HP * 0.9, 0, Z(ri), 0, boxOf(HP * 2, HP, HP * 1.4, 0x8d949a));
      label(`${tr("Substation", "Trạm biến áp")} · ${f.root_kv_ll} kV`, X(ri) - HP * 0.9, HP * 2.1 + ext * 0.06, Z(ri), cssColor("var(--fg)") || "#444", lab);
    }
    // a recloser at the head of the feeder, an automatic switch at the head of every other zone
    f.zones.forEach((z, i) => {
      if (z.start == null) return;
      const s = z.start, r = rotOf(s), c = cssColor(zoneColor(i));
      { const [ax, az] = acrossOf(s); place(i === 0 ? tRec : tSw, HP * 0.3, X(s) - az * HP * 0.07, HP * 0.52, Z(s) + ax * HP * 0.07, r, boxOf(HP * 0.2, HP * 0.24, HP * 0.16, 0x6b7378)); }
      const ring = new T.Mesh(new T.RingGeometry(HP * 0.55, HP * 0.75, 40), new T.MeshBasicMaterial({ color: new T.Color(c).convertSRGBToLinear(), side: T.DoubleSide }));
      ring.rotation.x = -Math.PI / 2; ring.position.set(X(s), 0.05, Z(s)); scene.add(ring);
      label(z.name, X(s), HP * 1.45, Z(s), c, lab * 0.85);
    });
    // transformers: pole-top units at the loads (small feeders) or at each distribution transformer of the model
    const xf = [];
    const besidePole = (bi, dist) => { const [ax, az] = acrossOf(bi); return [X(bi) - az * dist, Z(bi) + ax * dist]; };
    if (ok && (rich || !d.edge_kind.includes("T"))) {
      (d.loads || []).forEach(([bi]) => { if (dirOf[bi] != null) { const [x, z] = besidePole(bi, HP * 0.12); xf.push([x, HP * 0.55, z, rotOf(bi)]); } });
    } else if (ok) {
      const done = new Set();
      E.forEach(([a], i) => {
        if (d.edge_kind[i] !== "T") return;
        const key = `${B[a][1]},${B[a][2]}`;
        if (done.has(key) || dirOf[a] == null) return;
        done.add(key);
        const [x, z] = besidePole(a, HP * 0.12); xf.push([x, HP * 0.55, z, rotOf(a)]);
      });
    }
    instancedModel(tXf, HP * 0.24, xf, { geo: new T.CylinderGeometry(HP * 0.07, HP * 0.07, HP * 0.2, 10), mat: steel });
    // capacitor banks and voltage regulators where the model has them
    const nCap = ok ? (d.caps || []).length : 0, nReg = ok ? [...d.edge_kind].filter(k => k === "R").length : 0;
    if (ok) {
      (d.caps || []).forEach(([bi]) => place(tCap, HP * 0.3, X(bi), HP * 0.48, Z(bi), rotOf(bi), can(HP * 0.08, HP * 0.2, 0x8f9aa3)));
      E.forEach(([a], i) => {
        if (d.edge_kind[i] !== "R") return;
        const [x, z] = besidePole(a, HP * 0.5);
        place(tReg, HP * 0.55, x, 0, z, rotOf(a), can(HP * 0.14, HP * 0.5, 0x8f9aa3));
      });
    }

    // camera and controls
    const cam = new T.PerspectiveCamera(38, W / H, Math.max(0.05, HP * 0.05), ext * 12);
    let ctl = null;
    const draw = () => ren.render(scene, cam);
    const home = () => { cam.position.set(ext * 0.55, ext * 0.62, ext * 0.75); if (ctl) ctl.target.set(0, 0, 0); cam.lookAt(0, 0, 0); };
    if (T.OrbitControls) {
      ctl = new T.OrbitControls(cam, ren.domElement);
      ctl.screenSpacePanning = true; ctl.maxPolarAngle = Math.PI * 0.49;
      ctl.minDistance = HP * 2.5; ctl.maxDistance = ext * 4;
      ctl.addEventListener("change", draw);
    }
    home(); if (ctl) ctl.update(); draw();

    // toolbar and key
    const btn = "font:600 12.5px var(--sans,system-ui);padding:5px 10px;border-radius:6px;border:1px solid var(--rule,#ccc);background:var(--surface,#fff);color:var(--fg,#222);cursor:pointer";
    const bar = document.createElement("div");
    bar.style.cssText = "position:absolute;top:8px;left:8px;display:flex;gap:6px;flex-wrap:wrap";
    bar.innerHTML = `<button type="button" data-a="home" style="${btn}">${esc(tr("Reset view", "Góc nhìn ban đầu"))}</button>` +
      `<button type="button" data-a="top" style="${btn}">${esc(tr("From above", "Nhìn từ trên"))}</button>` +
      `<button type="button" data-a="labels" aria-pressed="true" style="${btn}">${esc(tr("Labels", "Nhãn"))}</button>`;
    wrap.appendChild(bar);
    bar.addEventListener("click", e => {
      const a = e.target.closest("button"); if (!a) return;
      if (a.dataset.a === "home") { home(); if (ctl) ctl.update(); }
      if (a.dataset.a === "top") { cam.position.set(0, ext * 1.25, 0.01); if (ctl) { ctl.target.set(0, 0, 0); ctl.update(); } cam.lookAt(0, 0, 0); }
      if (a.dataset.a === "labels") { const on = a.getAttribute("aria-pressed") !== "true"; a.setAttribute("aria-pressed", String(on)); labels.forEach(l => (l.visible = on)); }
      draw();
    });
    const sw = c => `<span style="display:inline-block;width:12px;height:12px;border-radius:2px;background:${c};vertical-align:-2px;margin-right:5px"></span>`;
    const key = document.createElement("p");
    key.style.cssText = "margin:8px 0 0;font:13px/1.5 var(--sans,system-ui);color:var(--muted,#666);display:flex;flex-wrap:wrap;gap:4px 16px";
    const nS = ok ? [...d.edge_kind].filter(k => k === "S").length : 0;
    key.innerHTML = [
      `${sw("#7a5a3a")}${esc(tr("wooden pole with cross-arm", "cột gỗ có xà ngang"))}`,
      `${sw(cssColor(zoneColor(0)))}${esc(tr("conductor, one wire per phase, coloured by zone", "dây dẫn, mỗi pha một dây, màu theo vùng"))}`,
      `${sw("#6b7378")}${esc(tr("recloser at the feeder head, automatic switch at each zone head (ringed)", "recloser ở đầu tuyến, dao tự động ở đầu mỗi vùng (có vòng tròn)"))}`,
      `${sw("#8f9aa3")}${esc(tr(`pole-top transformers (${xf.length}), capacitors (${nCap}), regulators (${nReg})`,
                                `máy biến áp trên cột (${xf.length}), tụ bù (${nCap}), máy điều áp (${nReg})`))}`,
      nS ? esc(tr(`${nS} switch spans drawn in a stronger shade`, `${nS} đoạn dao cắt vẽ màu đậm hơn`)) : "",
      esc(tr("Drag to rotate, right-drag to move, scroll to zoom.", "Kéo để xoay, chuột phải để dời, cuộn để phóng to.")),
    ].filter(Boolean).map(s => `<span>${s}</span>`).join("");
    stage.appendChild(key);
    if (!ok) {
      const warn = document.createElement("p"); warn.className = "fm-wait";
      warn.textContent = tr("Equipment detail is not available for this feeder; every line is drawn as three-phase.", "Chưa có dữ liệu thiết bị cho lưới này; mọi đoạn được vẽ như ba pha.");
      stage.appendChild(warn);
    }
    three = {
      dispose() { if (ctl) ctl.dispose(); ren.dispose(); },
      resize() { const w = stage.clientWidth || W, h = Math.round(Math.min(620, Math.max(360, w * 0.66))); ren.setSize(w, h); cam.aspect = w / h; cam.updateProjectionMatrix(); draw(); },
    };
  }

  function render() {
    if (!DATA || !cur) return;
    const f = DATA.feeders[cur];
    if (three) { try { three.dispose(); } catch (e) { /* ignore */ } three = null; }
    drawLegend(f);
    if (mode === "map") drawMap(f); else if (mode === "oneline") drawOneLine(f); else drawThree(f);
  }
  function setMode(m) { mode = m; modes.forEach(b => b.setAttribute("aria-pressed", String(b.dataset.fmMode === m))); render(); }

  function init() {
    load().then(d => {
      sel.innerHTML = Object.entries(d.feeders).map(([k, f]) => `<option value="${k}">${esc(f.label)}</option>`).join("");
      cur = sel.value; render();
    }).catch(err => { stage.innerHTML = `<p class="fm-wait">feeder_maps.json: ${esc(err.message)}</p>`; });
  }
  sel.addEventListener("change", () => { cur = sel.value; render(); });
  modes.forEach(b => b.addEventListener("click", () => setMode(b.dataset.fmMode)));
  new MutationObserver(() => render()).observe(root, { attributes: true, attributeFilter: ["lang", "data-theme"] });
  let rt; window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => { if (mode === "map") render(); else if (mode === "3d" && three && three.resize) three.resize(); }, 200); });
  const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); init(); } }, { rootMargin: "300px" });
  io.observe(box);
})();
