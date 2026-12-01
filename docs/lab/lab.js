/* Feeder lab. Hand-written; every number is read from ../monitor/data.json (scripts/export_control_room.py)
   and ../study/data.js (scripts/build_study_site.py), both built from results/. Nothing is re-run here.
   The 3D town comes from scene3d.js; this file decides what it shows at each step. */
(() => {
  "use strict";
  const root = document.documentElement;
  const store = { get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }, set(k, v) { try { if (v == null) localStorage.removeItem(k); else localStorage.setItem(k, v); } catch (e) {} } };
  const params = new URLSearchParams(location.search);
  const vi = () => root.lang === "vi";
  const tr = (en, v) => (vi() ? v : en);
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const B = (en, v) => `<span data-l="en">${en}</span><span data-l="vi">${v}</span>`;
  const F = {
    n: x => Math.round(x).toLocaleString("en-US"),
    n1: x => Number(x).toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 }),
    pct: x => (100 * x).toFixed(1) + "%",
    d2: x => Number(x).toFixed(2), d3: x => Number(x).toFixed(3), s: x => String(x),
  };
  const fmtR = r => (r < 1 ? String(r) : F.n(r));
  const $ = id => document.getElementById(id);
  let S = null, D = null, G = null, SC = null;
  const sheetEl = $("sheet");
  if (sheetEl) sheetEl.addEventListener("click", e => { if (e.target === sheetEl || e.target.closest(".sheet-x")) sheetEl.close(); });
  const sheetOpen = () => !!(sheetEl && sheetEl.open);

  /* ---------- language, theme and scene style ---------- */
  const rerender = [];
  const setLang = (l, save) => {
    root.lang = l === "vi" ? "vi" : "en";
    document.title = vi() ? "Self-Healing Feeder: Phòng thực hành lưới" : "Self-Healing Feeder: Feeder lab";
    document.querySelectorAll("[data-set-lang]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.setLang === root.lang)));
    if (save) { store.set("shf-lang", root.lang); try { const u = new URL(location.href); u.searchParams.set("lang", root.lang); history.replaceState(null, "", u); } catch (e) {} }
    rerender.forEach(f => f());
    placeTitle();
  };
  document.querySelectorAll("[data-set-lang]").forEach(b => b.addEventListener("click", () => setLang(b.dataset.setLang, true)));
  let theme = ["auto", "light", "dark"].includes(params.get("theme")) ? params.get("theme") : (store.get("shf-theme") || "auto");
  const tbtn = $("theme-btn");
  const themeLabel = () => { tbtn.textContent = (vi() ? { auto: "Tự động", light: "Sáng", dark: "Tối" } : { auto: "Auto", light: "Light", dark: "Dark" })[theme]; };
  const sceneFromTheme = () => { const light = theme === "light" || (theme === "auto" && matchMedia("(prefers-color-scheme: light)").matches); return light ? "day" : "night"; };
  tbtn.addEventListener("click", () => {
    theme = { auto: "light", light: "dark", dark: "auto" }[theme]; store.set("shf-theme", theme);
    if (theme === "auto") root.removeAttribute("data-theme"); else root.dataset.theme = theme;
    store.set("shf-lab-scene", null); setScene(sceneFromTheme()); themeLabel();
  });
  rerender.push(themeLabel);
  const barH = () => { const b = document.querySelector(".bar"); if (b) root.style.setProperty("--barh", b.offsetHeight + "px"); };
  addEventListener("resize", barH);
  /* the layer tabs and the left panel sit just under the title block, whatever its height (a status line can wrap) */
  const title = document.querySelector(".title");
  const placeTitle = () => { if (title) root.style.setProperty("--title-b", (title.offsetTop + title.offsetHeight + 10) + "px"); };
  if (title) {
    new MutationObserver(placeTitle).observe(title, { childList: true, subtree: true, characterData: true });   // new status text or options
    if (window.ResizeObserver) new ResizeObserver(placeTitle).observe(title);                                    // fonts, wrapping
  }
  addEventListener("resize", placeTitle);

  /* ---------- motion ---------- */
  const reduce = (() => { try { return matchMedia("(prefers-reduced-motion: reduce)").matches; } catch (e) { return false; } })();
  let timers = [];
  const later = (ms, f) => { if (reduce) f(); else timers.push(setTimeout(f, ms)); };
  const clearTimers = () => { timers.forEach(clearTimeout); timers = []; };

  /* ---------- maths (KaTeX from cdnjs; the plain form shows until it loads) ---------- */
  let katexP = null;
  const loadKatex = () => katexP || (katexP = new Promise((res, rej) => {
    const css = document.createElement("link"); css.rel = "stylesheet"; css.href = "https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.css"; document.head.appendChild(css);
    const js = document.createElement("script"); js.src = "https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.js"; js.onload = res; js.onerror = rej; document.head.appendChild(js);
  }));
  const typeset = box => { if (!box) return; loadKatex().then(() => box.querySelectorAll("[data-tex]:not(.katex-done)").forEach(e => {
    try { window.katex.render(e.dataset.tex, e, { displayMode: e.classList.contains("tex-d"), throwOnError: false, strict: "ignore" }); e.classList.add("katex-done"); } catch (x) {}
  })).catch(() => {}); };
  const plainOf = t => t.replace(/\\dfrac\{([^{}]*)\}\{([^{}]*)\}/g, "($1)/($2)").replace(/\\text\{([^{}]*)\}/g, "$1").replace(/\\le\b/g, "≤").replace(/\\ge\b/g, "≥")
    .replace(/\\Delta/g, "Δ").replace(/\\Omega/g, "Ω").replace(/\\sum/g, "Σ").replace(/\\quad|\\;|\\,|\\ /g, " ").replace(/\\[a-zA-Z]+/g, "").replace(/[{}]/g, "").replace(/\s+/g, " ").trim();
  const tx = (src, d) => `<${d ? "div" : "span"} class="tex${d ? " tex-d" : ""}" data-tex="${esc(src)}">${esc(plainOf(src))}</${d ? "div" : "span"}>`;
  const tn = s => String(s).replace(/,/g, "{,}");
  const tt = (en, v) => `\\text{${tr(en, v)}}`;
  const mathBox = (title, rows, where, plug, plugLabel) => `<div class="mathbox"><h4>${title}</h4><div class="mb-rows">`
    + rows.map(([l, src]) => `<div>${l ? `<span class="mb-l">${l}</span>` : ""}${tx(src, true)}</div>`).join("") + `</div>`
    + (where && where.length ? `<dl class="mb-where">${where.map(([src, d]) => `<dt>${tx(src, false)}</dt><dd>${d}</dd>`).join("")}</dl>` : "")
    + (plug ? `<div class="mb-plug"><span class="mb-k">${plugLabel || B("With this fault", "Với sự cố này")}</span>${plug}</div>` : "") + `</div>`;

  /* ---------- what kind of number ---------- */
  const SRC = {
    sim: ["Simulated", "Mô phỏng", "OpenDSS power flow of the IEEE 123-bus feeder", "Trào lưu công suất OpenDSS của lưới IEEE 123 nút"],
    der: ["Derived", "Suy ra", "computed from simulated values by a fixed formula", "tính từ số mô phỏng bằng công thức cố định"],
    mod: ["Model", "Mô hình", "output of the gradient-boosted trees, on buses left out of training", "đầu ra của cây tăng cường gradient, trên bus không dùng khi học"],
    rule: ["Rule", "Luật", "fixed-threshold fault passage indicator", "chỉ báo dòng sự cố theo ngưỡng cố định"],
  };
  const tag = k => `<span class="tag ${k}" title="${esc(tr(SRC[k][2], SRC[k][3]))}"><i></i>${B(SRC[k][0], SRC[k][1])}</span>`;

  /* ---------- state ---------- */
  let cur = 0, stage = 0, layer = "zones", selDev = null, guess = null, tab = "switch", popFor = null, openRow = null, openQ = null, orderShown = -1;
  const STAGES = [
    { en: "Before", vi: "Trước", layer: "zones" }, { en: "Fault", vi: "Sự cố", layer: "zones" }, { en: "Readings", vi: "Số đo", layer: "current" },
    { en: "FPI rule", vi: "Luật FPI", layer: "fpi" }, { en: "Model", vi: "Mô hình", layer: "model" }, { en: "Restore", vi: "Khôi phục", layer: "restore" },
  ];
  const LAYERS = [["zones", "Zones", "Vùng"], ["current", "Current change", "Thay đổi dòng"], ["voltage", "Voltage", "Điện áp"], ["fpi", "FPI flags", "Cờ FPI"], ["model", "Model", "Mô hình"], ["restore", "Restore", "Khôi phục"]];
  let ZC = {}, ZONES = [], ZI = {}, PAR = {};
  const inc = () => D.incidents[cur];
  const pred = () => inc().ml_top[0].zone;
  const meas = d => inc().meas[d];
  const dImax = m => Math.max(m.dIa, m.dIb, m.dIc);
  const Imax = m => Math.max(m.Ia, m.Ib, m.Ic);
  const vMin = m => Math.min(m.Va, m.Vb, m.Vc);
  const vMinPre = m => Math.min(m.Vapre, m.Vbpre, m.Vcpre);
  const ancestors = z => { const o = []; let p = PAR[z]; while (p) { o.push(p); p = PAR[p]; } return o; };
  const chainTo = z => ancestors(z).reverse().concat(z);
  const typeName = t => ({ SLG: ["single line to ground", "chạm đất một pha"], LL: ["line to line", "hai pha chạm nhau"], LLG: ["two lines to ground", "hai pha chạm đất"], "3PH": ["three-phase", "ba pha"] }[t] || [t, t]);
  const zoneSpan = z => `<b style="color:${ZC[z] || "inherit"}">${esc(z)}</b>`;
  const revealed = () => guess != null || stage >= 4;
  const ordersFor = z => D.orders[z] || [];
  const isolatedBy = z => { for (const l of ordersFor(z)) { const m = l.match(/^Isolate: open (.+?)\.$/); if (m) return m[1].split(/,\s*/); } return []; };
  const devKind = d => (S.config.sectionalizers || {})[d] || "";
  /* the device names in data.js are English; the Vietnamese view translates the three patterns they use */
  const devKindVi = t => { let m;
    if ((m = t.match(/^Feeder-head recloser \((.+)\)$/))) return `Recloser đầu tuyến (${m[1]})`;
    if ((m = t.match(/^Added auto-switch (\S+) on line (\S+)$/))) return `Dao tự động ${m[1]} thêm vào trên đoạn ${m[2]}`;
    if ((m = t.match(/^IEEE (\S+) \((.+)\)$/))) return `Dao ${m[1]} của mô hình IEEE (${m[2]})`;
    return t; };
  const devKindB = d => B(esc(devKind(d)), esc(devKindVi(devKind(d))));
  const zoneKft = z => (ZI[z] ? +ZI[z].line_kft : null);
  const patrol = z => (z && z !== "none" && z === inc().zone ? zoneKft(z) : S.derived.total_kft);
  let ADJ = null;
  const routeTo = bus => {
    if (!ADJ) { ADJ = {}; G.edges.forEach(([u, v]) => { (ADJ[u] = ADJ[u] || []).push(v); (ADJ[v] = ADJ[v] || []).push(u); }); }
    const prev = {}, q = ["150", "150r"].filter(b => ADJ[b]); q.forEach(b => { prev[b] = null; });
    while (q.length) { const b = q.shift(); if (b === bus) break; (ADJ[b] || []).forEach(n => { if (!(n in prev)) { prev[n] = b; q.push(n); } }); }
    if (!(bus in prev)) return null; const out = []; for (let b = bus; b != null; b = prev[b]) out.unshift(b); return out;
  };
  const mixHex = (a, b, t) => { const ca = [a >> 16, (a >> 8) & 255, a & 255], cb = [b >> 16, (b >> 8) & 255, b & 255]; const c = ca.map((x, i) => Math.round(x + (cb[i] - x) * t)); return (c[0] << 16) | (c[1] << 8) | c[2]; };

  /* ---------- the 3D scene for the step and layer ---------- */
  let restoreState = null;
  function paint3D(animate) {
    if (!SC) return;
    clearTimers();
    const it = inc(), p = pred(), PAL = SC.PAL, faulted = stage >= 1;
    const hot = new Set(faulted && stage <= 2 ? chainTo(it.zone) : []);
    const base = (z, ph) => [SC.zoneColour(z), 0.85, 1];
    SC.setFault(faulted ? it.bus : null);
    SC.setFlow(faulted && stage <= 2 ? routeTo(String(it.bus)) : null);
    SC.setBars(null); SC.setTies(() => false); SC.setLights(() => true);
    const markers = extra => SC.setMarkers(d => Object.assign({ sel: d === selDev }, extra ? extra(d) : {}));
    restoreState = null;
    if (layer === "zones") { SC.setWires((z, ph) => hot.has(z) ? [PAL.hot, 1, 1.8] : base(z, ph)); markers(); }
    if (layer === "current") {
      SC.setWires((z, ph) => hot.has(z) ? [PAL.hot, 0.9, 1.6] : [SC.zoneColour(z), 0.35, 1]);
      if (faulted) { const mx = Math.max(...G.devices.map(([d]) => dImax(meas(d))), 1e-9); const v = {}; G.devices.forEach(([d]) => { v[d] = Math.sqrt(dImax(meas(d)) / mx); }); SC.setBars(v); }
      markers();
    }
    if (layer === "voltage") {
      const v = d => (faulted ? vMin(meas(d)) : vMinPre(meas(d)));
      const lo = Math.min(...G.devices.map(([d]) => v(d))), hi = S.config.v_min_pu;
      SC.setWires(z => { if (!z || !meas(z)) return [PAL.wire, 0.6, 1]; const t = hi > lo ? Math.max(0, Math.min(1, (v(z) - lo) / (hi - lo))) : 1; return [mixHex(PAL.bad, PAL.ok, t), 0.95, 1.3]; });
      markers();
    }
    if (layer === "fpi") {
      if (faulted && stage >= 3 || faulted && layer === "fpi") {
        const fl = it.fpi_flagged.slice().sort((a, b) => ancestors(a).length - ancestors(b).length);
        SC.setWires(z => [SC.zoneColour(z), 0.3, 1]); markers();
        const lit = new Set();
        fl.forEach((d, i) => later(animate ? 250 + 450 * i : 0, () => { lit.add(d); markers(x => lit.has(x) ? { colour: PAL.warn } : {}); }));
        later(animate ? 450 * fl.length + 600 : 0, () => SC.setWires(z => z === it.fpi ? [PAL.warn, 1, 1.8] : [SC.zoneColour(z), 0.25, 1]));
      } else { SC.setWires(base); markers(); }
    }
    if (layer === "model") {
      if (faulted) {
        const pz = {}; it.ml_top.forEach(t => { pz[t.zone] = t.p; });
        SC.setWires(z => [SC.zoneColour(z), 0.3, 1]); markers();
        later(animate ? 700 : 0, () => { SC.setWires(z => z in pz ? [PAL.accent, 0.3 + 0.7 * pz[z], 1 + pz[z]] : [PAL.wire, 0.4, 1]); markers(d => d === p ? { colour: PAL.accent } : {}); });
      } else { SC.setWires(base); markers(); }
    }
    if (layer === "restore") {
      if (faulted) restoreOnScene(p, animate && stage === 5, markers);
      else { SC.setWires(base); markers(); }
    }
  }
  function restoreOnScene(z, animate, markers) {
    const PAL = SC.PAL, ord = ordersFor(z), st = {}, mk = {}, ties = new Set();
    ZONES.forEach(x => { st[x] = "up"; });
    const list = t => t.split(/,\s*/).map(x => x.trim()).filter(Boolean);
    const col = s => s === "fault" ? [PAL.bad, 1, 1.6] : s === "dark" ? [PAL.dark, 0.5, 1] : s === "back" ? [PAL.ok, 1, 1.5] : [PAL.accent, 0.9, 1.1];
    const draw = () => {
      SC.setWires(x => x ? col(st[x]) : [PAL.wire, 0.5, 1]);
      SC.setLights(x => !x || (st[x] !== "dark" && st[x] !== "fault"));
      SC.setTies(n => ties.has(n));
      markers(d => mk[d] ? { colour: mk[d] } : {});
    };
    const apply = (line, i) => {
      let m;
      if ((m = line.match(/recloser (\S+) trips/))) { ZONES.forEach(x => { st[x] = "dark"; }); mk[m[1]] = PAL.bad; }
      else if ((m = line.match(/^Isolate: open (.+?)\.$/))) { list(m[1]).forEach(d => { mk[d] = PAL.bad; }); st[z] = "fault"; }
      else if ((m = line.match(/^Re-close (\S+?): zones (.+?) restored/))) { delete mk[m[1]]; list(m[2]).forEach(x => { if (x in st) st[x] = "up"; }); }
      else if ((m = line.match(/^Close tie (\S+).*?zones (.+?) restored/))) { ties.add(m[1]); list(m[2]).forEach(x => { if (x in st) st[x] = "back"; }); }
      orderShown = i; draw(); renderStep();
    };
    restoreState = st;
    if (!ord.length) { draw(); return; }
    if (!animate) { ord.forEach(apply); return; }
    draw(); ord.forEach((line, i) => later(500 + 1400 * i, () => apply(line, i)));
  }

  /* ---------- labels over the scene, every frame ---------- */
  const pinEls = {};
  function pinsSetup() {
    const box = $("pins"); box.innerHTML = ""; for (const k in pinEls) delete pinEls[k];
    G.devices.forEach(([d]) => { const l = document.createElement("div"); l.className = "devl"; box.appendChild(l); pinEls["l:" + d] = l; });
    ["fault", "src", "fpi", "model"].forEach(k => { const d = document.createElement("div"); d.className = "pin" + (k === "fpi" ? " l" : k === "model" ? " r" : ""); box.appendChild(d); pinEls[k] = d; });
  }
  function pinsContent() {
    const it = inc(), p = pred();
    G.devices.forEach(([d]) => { const v = stage >= 1 && layer === "current" ? `<b>${F.n(dImax(meas(d)))} A</b>` : layer === "voltage" ? `<b>${F.d3(stage >= 1 ? vMin(meas(d)) : vMinPre(meas(d)))}</b>` : ""; pinEls["l:" + d].innerHTML = esc(d) + v; });
    const chip = (cls, ic, a, b) => `<span class="chip ${cls}"><span class="ic">${ic}</span><span>${a}<small>${b}</small></span></span><div class="stem"></div>`;
    pinEls.fault.innerHTML = chip("red", "!", B(`Fault, bus ${esc(it.bus)}`, `Sự cố, bus ${esc(it.bus)}`), `${esc(it.ftype)} · ${fmtR(it.r_ohm)} Ω`);
    pinEls.src.innerHTML = chip("plain", "S", B("Substation", "Trạm biến áp"), B(`${S.config.base_kv} kV source`, `nguồn ${S.config.base_kv} kV`));
    pinEls.fpi.innerHTML = it.fpi === "none" ? "" : chip("amber", "F", B(`FPI blames ${esc(it.fpi)}`, `FPI chỉ ${esc(it.fpi)}`), B(`${it.fpi_flagged.length} switches flagged`, `${it.fpi_flagged.length} dao bật cờ`));
    pinEls.model.innerHTML = chip("blue", "M", B(`Model names ${esc(p)}`, `Mô hình chọn ${esc(p)}`), `p = ${F.d3(it.ml_top[0].p)}`);
  }
  function onFrame(api) {
    const it = inc(); if (!it) return;
    const put = (el, key, show) => { if (!el) return; const [x, y, vis] = api.project(key); const on = show && vis; el.style.display = on ? "" : "none"; if (on) { el.style.left = x + "px"; el.style.top = y + "px"; } };
    G.devices.forEach(([d]) => put(pinEls["l:" + d], d, true));
    put(pinEls.fault, "fault", stage >= 1); put(pinEls.src, "src", true);
    put(pinEls.fpi, it.fpi, stage >= 3 && it.fpi !== "none"); put(pinEls.model, pred(), stage >= 4);
    const card = $("card");
    if (popFor && !card.hidden) {
      const [x, y, vis] = api.project(popFor === "fault" ? "fault" : popFor);
      const world = $("world"), W = world.clientWidth, H = world.clientHeight, w = card.offsetWidth;
      // keep the card below the sticky project bar, so its close button is always on screen
      const bar = document.querySelector("header.bar"), wTop = world.getBoundingClientRect().top;
      const safe = Math.max(8, (bar ? bar.getBoundingClientRect().bottom - wTop : 0) + 8);
      const top0 = W < 1000 ? safe : Math.max(70, safe), bottom0 = W < 1000 ? 8 : 160;
      card.style.maxHeight = Math.max(160, H - top0 - bottom0) + "px";
      const h = card.offsetHeight;
      let L = x + 40, Tp = y - h - 20; if (L + w > W - 370) L = x - w - 40; L = Math.max(360, Math.min(L, W - w - 370));
      if (W < 1000) { L = Math.max(8, Math.min(x - w / 2, W - w - 8)); Tp = y - h - 30; }
      Tp = Math.max(top0, Math.min(Tp, H - h - bottom0));
      card.style.left = L + "px"; card.style.top = Tp + "px"; card.style.visibility = vis ? "" : "hidden";
    }
  }

  /* ---------- the floating card ---------- */
  function closeCard() { popFor = null; $("card").hidden = true; }
  // a second click on the same pin closes its card
  function openCard(key) { if (popFor === key && !$("card").hidden) return closeCard(); popFor = key; renderCard(); }
  document.addEventListener("keydown", e => { if (e.key === "Escape" && popFor && !sheetOpen()) closeCard(); });
  function renderCard() {
    const card = $("card"); if (!popFor) { card.hidden = true; return; }
    const it = inc(); let h = `<button type="button" class="x" aria-label="Close">×</button>`;
    if (popFor === "fault") {
      const t = typeName(it.ftype), hm = meas("Sw1"), mm = hm ? dImax(hm) : 0;
      h += `<div class="h"><div><h3>${B(`Fault at bus ${esc(it.bus)}`, `Sự cố tại bus ${esc(it.bus)}`)}</h3><p class="sub">${B(t[0], t[1])} · ${fmtR(it.r_ohm)} Ω · ${B("load", "tải")} ${F.d2(it.load_mult)} × ${B("peak", "cao điểm")}</p></div><span class="state red">${esc(it.ftype)}</span></div>
        <div class="big">${F.n(mm)}<small>A</small></div><p class="sub">${B("largest change in phase current at the head recloser Sw1", "mức thay đổi dòng pha lớn nhất tại recloser đầu tuyến Sw1")}</p>
        <div class="mini">${["dIa", "dIb", "dIc"].map(k => `<i style="height:${Math.max(2, 34 * (hm ? hm[k] : 0) / (mm || 1))}px"></i>`).join("")}<span>a · b · c</span></div>
        <div class="srcl">${tag("der")}<span>${B("zone", "vùng")} ${revealed() ? zoneSpan(it.zone) : B("hidden until you decide", "ẩn tới khi bạn chọn")}</span></div>
        <div class="acts"><button type="button" class="abtn p" data-act="fly">${B("Fly to", "Bay tới")}</button><button type="button" class="abtn" data-act="explain">${B("Explain", "Giải thích")}</button></div>`;
    } else {
      const d = popFor, m = meas(d), pk = D.pickups[d], flag = it.fpi_flagged.includes(d);
      h += `<div class="h"><div><h3>${esc(d)}</h3><p class="sub">${devKindB(d)}</p></div>${stage >= 3 ? `<span class="state ${flag ? "amber" : "blue"}">${flag ? B("Flag raised", "Bật cờ") : B("No flag", "Không cờ")}</span>` : ""}</div>`;
      if (stage >= 1) h += `<div class="big">${F.n(dImax(m))}<small>A</small></div><p class="sub">${B("largest change in phase current", "mức thay đổi dòng pha lớn nhất")}</p>
        <div class="mini">${["dIa", "dIb", "dIc"].map(k => `<i style="height:${Math.max(2, 34 * m[k] / (dImax(m) || 1))}px"></i>`).join("")}<span>a · b · c</span></div>
        <div class="srcl">${tag("der")}<span>${B("phase pickup", "ngưỡng pha")} ${F.n(pk[0])} A</span></div>`;
      else h += `<div class="big">${F.d3(vMinPre(m))}<small>pu</small></div><p class="sub">${B("lowest phase voltage before the fault", "điện áp pha thấp nhất trước sự cố")}</p><div class="srcl">${tag("der")}</div>`;
      h += `<div class="acts"><button type="button" class="abtn p" data-act="fly">${B("Fly to", "Bay tới")}</button><button type="button" class="abtn" data-act="details">${B("See readings", "Xem số đo")}</button></div>`;
    }
    card.innerHTML = h; card.hidden = false;
    card.querySelector(".x").addEventListener("click", closeCard);
    const fly = card.querySelector('[data-act="fly"]'); if (fly) fly.addEventListener("click", () => SC && SC.flyTo(popFor === "fault" ? "fault" : popFor));
    const det = card.querySelector('[data-act="details"]'); if (det) det.addEventListener("click", () => showReadings(popFor));
    const ex = card.querySelector('[data-act="explain"]'); if (ex) ex.addEventListener("click", () => { setTab("formulas"); });
  }
  /* ---------- the readings sheet: a native modal <dialog> over half the screen (a bottom sheet on phones) with
     every value this switch records in this fault, its source and its formula ---------- */
  function openSheet(html) {
    const dlg = $("sheet"); $("sheet-body").innerHTML = html;
    if (!dlg.open) dlg.showModal();
    const sb = dlg.querySelector(".sh-b"); if (sb) sb.scrollTop = 0;
    const x = dlg.querySelector(".sheet-x"); if (x) x.focus();
    typeset(dlg);
  }
  function showReadings(d) {
    if (selDev !== d) { selDev = d; openRow = null; renderLeft(); paint3D(false); }
    openSheet(readingsHtml(d));
  }
  function readingsHtml(d) {
    const it = inc(), m = meas(d), pk = D.pickups[d], C = S.config, t = typeName(it.ftype), flag = it.fpi_flagged.includes(d);
    const PH = [["a", "Ia", "dIa", "Va", "Vapre", "dVa"], ["b", "Ib", "dIb", "Vb", "Vbpre", "dVb"], ["c", "Ic", "dIc", "Vc", "Vcpre", "dVc"]];
    const sgn = x => (x > 0 ? "+" : "") + F.d3(x);
    const th = (en, v, k) => `<th class="r">${B(en, v)}${k ? `<br>${tag(k)}` : ""}</th>`;
    let h = `<header class="sh-h"><div><p class="crumb">${B(`${esc(it.id)} · fault at bus ${esc(it.bus)} · ${t[0]} · ${fmtR(it.r_ohm)} Ω · load ${F.d2(it.load_mult)} × peak`,
        `${esc(it.id)} · sự cố tại bus ${esc(it.bus)} · ${t[1]} · ${fmtR(it.r_ohm)} Ω · tải ${F.d2(it.load_mult)} × cao điểm`)}</p>
      <h2 id="sheet-h">${B(`Readings at ${esc(d)}`, `Số đo tại ${esc(d)}`)}</h2>
      <p class="sub">${devKindB(d)} · ${B("from the substation", "từ trạm")}: ${chainTo(d).map(esc).join(" › ")}</p></div>
      <button type="button" class="sheet-x" aria-label="${esc(tr("Close", "Đóng"))}">×</button></header><div class="sh-b">`;
    if (stage < 1) h += `<p class="note">${B("The replay is still before the fault: these are the values the switch records once the fault starts.", "Phần phát lại vẫn ở trước sự cố: đây là các giá trị dao ghi được khi sự cố bắt đầu.")}</p>`;
    h += `<section class="sh-sec sh-lead"><div class="big">${F.n(Imax(m))}<small>A</small></div>
      <p class="sub">${B("largest phase current during the fault", "dòng pha lớn nhất trong lúc sự cố")} ${tag("sim")}</p>
      <p>${flag ? B(`Above a pickup (${F.n(pk[0])} A phase, ${F.n(pk[1])} A ground): the fixed-threshold rule raises this switch's flag.`, `Vượt ngưỡng (pha ${F.n(pk[0])} A, đất ${F.n(pk[1])} A): luật ngưỡng cố định bật cờ ở dao này.`)
        : B(`Below both pickups (${F.n(pk[0])} A phase, ${F.n(pk[1])} A ground): no flag at this switch.`, `Dưới cả hai ngưỡng (pha ${F.n(pk[0])} A, đất ${F.n(pk[1])} A): dao này không bật cờ.`)} ${tag("rule")}</p></section>`;
    h += `<section class="sh-sec"><h3>${B("Current by phase", "Dòng điện theo pha")}</h3><div class="tw"><table class="sh-t"><thead><tr><th>${B("Phase", "Pha")}</th>
        ${th("During the fault (A)", "Trong sự cố (A)", "sim")}${th("Change ΔI (A)", "Thay đổi ΔI (A)", "der")}${th("× phase pickup", "× ngưỡng pha", "der")}</tr></thead><tbody>`
      + PH.map(([p, I, dI]) => `<tr><td>${p}</td><td class="r">${F.n1(m[I])}</td><td class="r">${F.n1(m[dI])}</td><td class="r">${F.d2(m[I] / pk[0])}</td></tr>`).join("")
      + `</tbody></table></div>
      <dl class="fsum zd"><dt>${B("Residual current I₀", "Dòng thứ tự không I₀")} ${tag("der")}</dt><dd>${F.n1(m.I0)} A</dd>
        <dt>3I₀ ${B("vs ground pickup", "so với ngưỡng đất")}</dt><dd>${F.n1(3 * m.I0)} A · ${F.d2(3 * m.I0 / pk[1])} × ${F.n(pk[1])} A</dd></dl></section>`;
    h += `<section class="sh-sec"><h3>${B("Voltage by phase", "Điện áp theo pha")}</h3><div class="tw"><table class="sh-t"><thead><tr><th>${B("Phase", "Pha")}</th>
        ${th("Before (pu)", "Trước (pu)", "sim")}${th("During the fault (pu)", "Trong sự cố (pu)", "sim")}${th("Change ΔV (pu)", "Thay đổi ΔV (pu)", "der")}</tr></thead><tbody>`
      + PH.map(([p, , , V, Vp, dV]) => `<tr><td>${p}</td><td class="r">${F.d3(m[Vp])}</td><td class="r">${F.d3(m[V])}</td><td class="r">${sgn(m[dV])}</td></tr>`).join("")
      + `</tbody></table></div></section>`;
    h += `<section class="sh-sec"><h3>${B("Fixed-threshold rule (FPI) in this fault", "Luật ngưỡng cố định (FPI) trong sự cố này")} ${tag("rule")}</h3>
      <dl class="fsum zd"><dt>${B("Phase pickup · ground pickup", "Ngưỡng pha · ngưỡng đất")}</dt><dd>${F.n(pk[0])} · ${F.n(pk[1])} A</dd>
        <dt>${B("Flag at this switch", "Cờ ở dao này")}</dt><dd>${flag ? B("raised", "bật") : B("not raised", "không bật")}</dd>
        <dt>${B("Switches flagged", "Các dao bật cờ")}</dt><dd>${it.fpi_flagged.map(esc).join(", ") || B("none", "không có")}</dd>
        <dt>${B("Zone the rule blames", "Vùng luật chỉ ra")}</dt><dd>${it.fpi === "none" ? B("none", "không có") : esc(it.fpi)}</dd></dl></section>`;
    h += `<section class="sh-sec"><h3>${B("The model in this fault", "Mô hình trong sự cố này")} ${tag("mod")}</h3>` + (revealed()
      ? `<div class="tw"><table class="sh-t"><thead><tr><th>${B("Zone", "Vùng")}</th><th class="r">${B("Probability", "Xác suất")}</th></tr></thead><tbody>${it.ml_top.map(z => `<tr><td>${zoneSpan(z.zone)}</td><td class="r">${F.d3(z.p)}</td></tr>`).join("")}</tbody></table></div>
        <dl class="fsum zd"><dt>${B("Zone that holds the fault", "Vùng có sự cố thật")}</dt><dd>${zoneSpan(it.zone)}</dd></dl>`
      : `<p class="sub">${B("Hidden until you pick a zone or the replay reaches the Model step.", "Ẩn tới khi bạn chọn vùng hoặc phần phát lại tới bước Mô hình.")}</p>`) + `</section>`;
    h += `<section class="sh-sec"><h3>${B("Formulas, with this switch's numbers", "Công thức, thay số của dao này")}</h3>${FX.di(d, m, pk, C)}${FX.i0(d, m, pk, C)}${FX.pk(d, m, pk, C)}${FX.dv(d, m, pk, C)}</section>`;
    h += `<p class="sub">${B("Simulated: OpenDSS power flow of the IEEE 123-bus feeder. Derived: computed from simulated values by a fixed formula. Rule: the fixed-threshold indicator. Model: gradient-boosted trees on buses left out of training.",
      "Mô phỏng: trào lưu công suất OpenDSS của lưới IEEE 123 nút. Suy ra: tính từ số mô phỏng bằng công thức cố định. Luật: chỉ báo theo ngưỡng cố định. Mô hình: cây tăng cường gradient trên bus không dùng khi học.")}</p></div>`;
    return h;
  }
  function selectDev(d, open) { const again = selDev === d; selDev = d; openRow = null; renderLeft(); if (tab === "switch") renderTab(); paint3D(false); if (open) { if (again) openCard(d); else { popFor = d; renderCard(); } } }

  /* ---------- left: the switches ---------- */
  function renderLeft() {
    const it = inc(), t = typeName(it.ftype), iso = stage === 5 ? isolatedBy(pred()) : [];
    $("sw-n").innerHTML = B(`${G.devices.length} switches`, `${G.devices.length} dao`);
    $("fsum").innerHTML = `<dt>${B("Bus", "Bus")}</dt><dd>${esc(it.bus)}</dd><dt>${B("Type", "Loại")}</dt><dd>${esc(it.ftype)} · ${B(t[0], t[1])}</dd>
      <dt>${B("Resistance", "Điện trở")}</dt><dd>${fmtR(it.r_ohm)} Ω</dd><dt>${B("Load", "Tải")}</dt><dd>${F.d2(it.load_mult)} × ${B("peak", "cao điểm")}</dd>
      <dt>${B("Zone", "Vùng")}</dt><dd>${revealed() ? zoneSpan(it.zone) : B("hidden until you decide", "ẩn tới khi bạn chọn")}</dd>`;
    $("sw-sub").innerHTML = stage >= 1 ? B("Largest change in phase current. Bar: phase current against the pickup (the mark).", "Mức thay đổi dòng pha lớn nhất. Thanh: dòng pha so với ngưỡng (vạch).") : B("Lowest phase voltage before the fault.", "Điện áp pha thấp nhất trước sự cố.");
    const devs = G.devices.map(([d]) => d), order = [], kids = z => devs.filter(d => PAR[d] === z).sort();
    const walk = (z, dep) => { order.push([z, dep]); kids(z).forEach(k => walk(k, dep + 1)); };
    devs.filter(d => !PAR[d]).forEach(r => walk(r, 0));
    $("tree").innerHTML = order.map(([d, dep]) => {
      const m = meas(d), pk = D.pickups[d], ratio = stage >= 1 ? Imax(m) / pk[0] : 0;
      const cls = iso.includes(d) ? "open" : (stage >= 4 && d === pred()) ? "pred" : (stage >= 3 && it.fpi_flagged.includes(d)) ? "flag" : "";
      return `<li><button type="button" class="d${Math.min(dep, 3)}" data-d="${d}" aria-current="${d === selDev}"><span class="t ${cls}"></span><span>${esc(d)}</span>
        <span class="v">${stage >= 1 ? `${F.n(dImax(m))}<small>A</small>` : `${F.d3(vMinPre(m))}<small>pu</small>`}</span><span class="k">${devKindB(d)}</span>
        ${stage >= 1 ? `<span class="thr${ratio > 1 ? " over" : ""}"><i style="width:${Math.min(100, 50 * ratio).toFixed(1)}%"></i></span>` : ""}</button></li>`;
    }).join("");
    $("tree").querySelectorAll("[data-d]").forEach(b => b.addEventListener("click", () => { selectDev(b.dataset.d, true); if (SC) SC.flyTo(b.dataset.d); }));
  }

  /* ---------- right top: which zone ---------- */
  function renderDecide() {
    const it = inc(), p = pred(), box = $("decide");
    let h = `<div class="ph" style="padding:0"><h2>${B("Which zone holds the fault?", "Sự cố nằm ở vùng nào?")}</h2><span>${revealed() ? tag("mod") : B("your call first", "bạn đoán trước")}</span></div>`;
    h += `<div class="zchips" role="group" aria-label="Your answer">${ZONES.map(z => `<button type="button" class="zchip" data-guess="${z}" aria-pressed="${z === guess}"><i style="background:${ZC[z]}"></i>${esc(z)}</button>`).join("")}</div>`;
    if (!revealed()) h += `<p class="sub">${B("Read the switches (steps 3 and 4 help), then pick a zone. The answer opens when you pick, or at the Model step.", "Đọc số đo các dao (bước 3 và 4 sẽ giúp), rồi chọn một vùng. Đáp án hiện khi bạn chọn, hoặc tới bước Mô hình.")}</p>`;
    else {
      h += `<ul class="rank">${it.ml_top.map((t, i) => `<li><span class="ic" style="background:${ZC[t.zone]}">${esc(t.zone.replace(/\D/g, ""))}</span><span>${esc(t.zone)}<span class="bar"><i style="width:${(100 * t.p).toFixed(1)}%;background:${t.zone === it.zone ? "var(--green)" : i ? "var(--muted)" : "var(--accent)"}"></i></span></span><span class="pv">${F.d3(t.p)}</span></li>`).join("")}</ul>`;
      const row = (who, z, k) => { const right = z === it.zone; return `<div class="vrow"><span class="who">${who}</span><span>${z && z !== "none" ? zoneSpan(z) : B("no flag", "không cờ")} ${k ? tag(k) : ""} <span class="${right ? "ok" : "no"}">${right ? B("right", "đúng") : B("wrong", "sai")}</span></span><span class="kft">${F.d2(patrol(z))} kft</span></div>`; };
      h += `<div class="verd"><div class="vrow vh"><span></span><span>${B("Zone named", "Vùng được chọn")}</span><span>${B("Patrol", "Tuần tra")}</span></div>${guess ? row(B("You", "Bạn"), guess) : ""}${row(B("FPI rule", "Luật FPI"), it.fpi, "rule")}${row(B("Model", "Mô hình"), p, "mod")}
        <div class="vrow"><span class="who">${B("Answer", "Đáp án")}</span><span>${zoneSpan(it.zone)} ${tag("sim")}</span><span class="kft">${F.d2(zoneKft(it.zone))} kft</span></div></div>`;
    }
    box.innerHTML = h;
    box.querySelectorAll("[data-guess]").forEach(b => b.addEventListener("click", () => { guess = b.dataset.guess; renderAll(false); }));
  }

  /* ---------- right bottom: switch, voltage, formulas, ask ---------- */
  function setTab(t) { tab = t; renderTab(); }
  function renderTab() {
    document.querySelectorAll("#tabs [data-tab]").forEach(b => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
    document.querySelectorAll("#rail [data-tab]").forEach(b => b.setAttribute("aria-current", String(b.dataset.tab === tab)));
    const box = $("tabbody");
    box.innerHTML = tab === "switch" ? switchHtml() : tab === "voltage" ? voltageHtml() : tab === "formulas" ? formulasHtml() : tab === "read" ? readHtml() : askHtml();
    box.querySelectorAll("[data-row]").forEach(b => b.addEventListener("click", () => { openRow = openRow === b.dataset.row ? null : b.dataset.row; renderTab(); }));
    box.querySelectorAll("[data-q]").forEach(b => b.addEventListener("click", () => { openQ = openQ === b.dataset.q ? null : b.dataset.q; renderTab(); }));
    box.querySelectorAll("[data-nav]").forEach(b => b.addEventListener("click", () => { const L = G.devices.map(x => x[0]), i = L.indexOf(selDev || inc().zone); selectDev(L[(i + (+b.dataset.nav) + L.length) % L.length], false); }));
    if (tab === "voltage") drawProfile();
    typeset(box);
  }
  /* the formula boxes of a switch, shared by the Switch tab and the readings sheet */
  const FX = {
    di: (d, m, pk, C) => mathBox(B("Before/after change", "Thay đổi trước/sau"),
          [["", `\\Delta I_\\phi = \\bigl\\lvert \\underline{I}_\\phi^{\\,\\text{fault}} - \\underline{I}_\\phi^{\\,\\text{pre}} \\bigr\\rvert`]],
          [["\\underline{I}", B("phasor: size and angle, so a shift in angle counts too", "phasor: có độ lớn và góc, nên góc lệch cũng tính")]],
          tx(`\\Delta I_a = ${tn(F.n1(m.dIa))},\\ \\Delta I_b = ${tn(F.n1(m.dIb))},\\ \\Delta I_c = ${tn(F.n1(m.dIc))}\\ \\text{A}`, true), B(`At ${esc(d)}`, `Tại ${esc(d)}`)),
    i0: (d, m, pk, C) => mathBox(B("Zero-sequence current", "Dòng thứ tự không"),
          [["", `I_0 = \\tfrac{1}{3}\\,\\bigl\\lvert \\underline{I}_a + \\underline{I}_b + \\underline{I}_c \\bigr\\rvert`]],
          [["I_0", B("non-zero only when current returns through the ground", "chỉ khác 0 khi có dòng quay về qua đất")]],
          tx(`3 I_0 = ${tn(F.n1(3 * m.I0))}\\ \\text{A}\\ ${3 * m.I0 > pk[1] ? ">" : "\\le"}\\ ${tn(F.n(pk[1]))}\\ \\text{A}`, true), B(`At ${esc(d)}`, `Tại ${esc(d)}`)),
    pk: (d, m, pk, C) => mathBox(B("Fixed thresholds from peak load", "Ngưỡng cố định theo tải cao điểm"),
          [[B("Phase", "Pha"), `I^{\\text{pick}}_{\\text{ph}} = ${C.fpi_phase_factor}\\, I_{pk}`], [B("Ground", "Đất"), `I^{\\text{pick}}_{\\text{gnd}} = \\max\\bigl(${C.fpi_ground_factor}\\, I_{pk},\\ ${C.fpi_ground_margin}\\, \\lvert 3 I_0 \\rvert_{pk}\\bigr)`],
           [B("Flag", "Bật cờ"), `\\max(I_a, I_b, I_c) > I^{\\text{pick}}_{\\text{ph}} \\ \\lor\\ 3 I_0 > I^{\\text{pick}}_{\\text{gnd}}`]],
          [["I_{pk}", B("current through the switch at peak load", "dòng qua dao lúc tải cao điểm")]],
          tx(`\\max(I_a, I_b, I_c) = ${tn(F.n1(Imax(m)))}\\ ${Imax(m) > pk[0] ? ">" : "\\le"}\\ ${tn(F.n(pk[0]))}\\ \\text{A}`, true), B(`At ${esc(d)}`, `Tại ${esc(d)}`)),
    dv: (d, m, pk, C) => mathBox(B("Change in voltage", "Thay đổi điện áp"),
          [["", `\\Delta V_\\phi = \\lvert \\underline{V}_\\phi^{\\,\\text{fault}} \\rvert - \\lvert \\underline{V}_\\phi^{\\,\\text{pre}} \\rvert`]],
          [["\\text{pu}", B("per unit: 1.00 is the nominal voltage", "đơn vị tương đối: 1.00 là điện áp định mức")]],
          tx(`\\Delta V_a = ${F.d3(m.dVa)},\\ \\Delta V_b = ${F.d3(m.dVb)},\\ \\Delta V_c = ${F.d3(m.dVc)}\\ \\text{pu}`, true), B(`At ${esc(d)}`, `Tại ${esc(d)}`)),
  };
  function switchHtml() {
    const d = selDev || inc().zone, m = meas(d), pk = D.pickups[d], C = S.config, it = inc(), L = G.devices.map(x => x[0]);
    const sp = (a, b, c) => { const k = Math.max(a, b, c, 1e-9); return [a, b, c].map(v => `<i style="height:${Math.max(2, 22 * v / k)}px"></i>`).join(""); };
    const row = (key, label, small, spark, value, kind, explain) => `<div class="row"><div class="row-m"><span class="l">${label}${explain ? `<button type="button" class="xbtn" data-row="${key}" aria-expanded="${openRow === key}">${openRow === key ? B("hide", "ẩn") : B("explain", "giải thích")}</button>` : ""}<small>${small}</small></span><span class="sp">${spark}</span><span class="val">${value}<small>${tag(kind)}</small></span></div>${explain && openRow === key ? explain() : ""}</div>`;
    let h = `<div class="sub">${B(`Switch ${L.indexOf(d) + 1} of ${L.length}`, `Dao ${L.indexOf(d) + 1} / ${L.length}`)} <button type="button" class="xbtn" data-nav="-1" aria-label="Previous switch">‹</button><button type="button" class="xbtn" data-nav="1" aria-label="Next switch">›</button></div>
      <p class="big2">${esc(d)}</p><p>${devKindB(d)}</p>`;
    if (stage < 1) h += `<p class="sub">${B("No fault yet: the rows show what this switch records once the fault starts.", "Chưa có sự cố: các dòng dưới là những gì dao ghi được khi sự cố bắt đầu.")}</p>`;
    h += `<div class="rows">`
      + row("i", B("Phase current", "Dòng pha"), "a · b · c", sp(m.Ia, m.Ib, m.Ic), `${F.n(Imax(m))} A`, "sim")
      + row("di", B("Change in current", "Thay đổi dòng"), B("fault − before", "sự cố − trước"), sp(m.dIa, m.dIb, m.dIc), `${F.n(dImax(m))} A`, "der", () => FX.di(d, m, pk, C))
      + row("i0", B("Residual current I₀", "Dòng thứ tự không I₀"), B(`vs ground pickup ${F.n(pk[1])} A`, `so với ngưỡng đất ${F.n(pk[1])} A`), `<i style="height:${Math.max(2, 22 * Math.min(1, 3 * m.I0 / pk[1]))}px"></i>`, `${F.n1(m.I0)} A`, "der", () => FX.i0(d, m, pk, C))
      + row("pk", B("Pickups", "Ngưỡng"), B("phase · ground", "pha · đất"), "", `${F.n(pk[0])} · ${F.n(pk[1])} A`, "der", () => FX.pk(d, m, pk, C))
      + row("fl", B("Flag raised", "Bật cờ"), B("fixed-threshold rule", "luật ngưỡng cố định"), "", it.fpi_flagged.includes(d) ? B("yes", "có") : B("no", "không"), "rule")
      + row("v", B("Lowest voltage", "Điện áp thấp nhất"), B("before → during", "trước → trong lúc"), sp(vMinPre(m), vMin(m), 0), `${F.d3(vMin(m))} pu`, "sim", () => FX.dv(d, m, pk, C))
      + `</div>`;
    return h;
  }
  /* "How to read" tab (AGENTS.md rule 9): what the scene, the current map layer, the panels and the timeline show.
     Words only; it follows the layer, which follows the step. */
  const LAYER_READ = {
    zones: ["Each switching zone has its own colour. Brighter, thicker lines mark the path the fault current takes.", "Mỗi vùng đóng cắt một màu. Đường sáng và dày hơn là đường dòng sự cố đi."],
    current: ["Columns on the switches grow with the change in current at each one; the tallest sit on the path to the fault.", "Cột trên các dao cao theo mức thay đổi dòng tại dao đó; cột cao nhất nằm trên đường tới chỗ sự cố."],
    voltage: ["Each zone is coloured by the lowest voltage at its switch: red is the lowest, green is at or above the allowed lower limit.", "Mỗi vùng tô theo điện áp thấp nhất tại dao của vùng: đỏ là thấp nhất, xanh là bằng hoặc trên giới hạn dưới cho phép."],
    fpi: ["Switches turn amber one by one, from the substation outwards, as the fixed-threshold rule flags them; then the zone the rule names turns amber.", "Các dao chuyển màu hổ phách lần lượt từ trạm ra khi luật ngưỡng cố định bật cờ; sau đó vùng mà luật chỉ ra chuyển màu hổ phách."],
    model: ["Line brightness and thickness follow the probability the model gives each of its top zones; the blue switch heads the zone it names.", "Độ sáng và độ dày của đường theo xác suất mô hình gán cho các vùng đầu bảng; dao màu xanh là đầu vùng mà mô hình chọn."],
    restore: ["The switching orders play one at a time: red is the isolated zone, dark lines have no power, green is fed through a tie, blue has power again.", "Lệnh thao tác chạy lần lượt: đỏ là vùng bị cô lập, đường tối là mất điện, xanh lá được cấp qua dao liên lạc, xanh dương đã có điện lại."],
  };
  function readHtml() {
    const L = LAYERS.find(x => x[0] === layer) || LAYERS[0], lr = LAYER_READ[layer] || LAYER_READ.zones;
    const li = (en, vi) => `<li>${B(en, vi)}</li>`;
    return `<h3>${B("How to read this screen", "Cách đọc màn hình này")}</h3><ul class="readlist">
      ${li("The town, hills, trees and birds are illustration: the test feeder has no real location. Poles and glowing lines are the feeder drawn from its OpenDSS bus coordinates; each building is one load point and goes dark when its zone loses power.", "Thị trấn, đồi, cây và chim chỉ để minh họa: lưới thử không có vị trí thật. Cột và đường dây sáng là lưới vẽ theo tọa độ bus trong OpenDSS; mỗi tòa nhà là một điểm tải, tắt đèn khi vùng của nó mất điện.")}
      <li>${B(`<b>Map layer now: ${L[1]}.</b> `, `<b>Lớp bản đồ đang xem: ${L[2]}.</b> `)}${B(lr[0], lr[1])}</li>
      ${li("Left panel: the measuring switches from the substation down. The number beside each is the value of the current layer; click one to open all its readings.", "Khung trái: các dao đo, từ trạm trở xuống. Số cạnh mỗi dao là giá trị của lớp đang xem; bấm một dao để mở mọi số đo của nó.")}
      ${li("Top right: guess the zone before the model answers. The answer opens when you pick one, or at the Model step.", "Trên bên phải: đoán vùng trước khi mô hình trả lời. Đáp án mở khi bạn chọn, hoặc tới bước Mô hình.")}
      ${li("Bottom: the six steps; Play runs them. The small chart is kW without power over time after the fault, on a log time axis: bars with automated switching, dashed line with manual switching. It is the study's plan for the zone the model names, computed at peak load, so it is the same for every fault in that zone.", "Dưới cùng: sáu bước; bấm Chạy để chạy hết. Biểu đồ nhỏ là kW mất điện theo thời gian sau sự cố, trục thời gian log: cột là đóng cắt tự động, nét đứt là đóng cắt bằng tay. Đây là phương án của nghiên cứu cho vùng mà mô hình chọn, tính ở tải cao điểm, nên như nhau cho mọi sự cố trong vùng đó.")}
      ${li("Every value carries a tag: Simulated (an OpenDSS result), Derived (computed from simulated values), Model, or Rule.", "Mỗi giá trị có nhãn: Mô phỏng (kết quả OpenDSS), Suy ra (tính từ số mô phỏng), Mô hình, hoặc Luật.")}
    </ul>`;
  }
  function voltageHtml() {
    const C = S.config;
    return `<h3>${B("Voltage from the substation to the fault", "Điện áp từ trạm tới chỗ sự cố")}</h3><p>${B("Lowest phase voltage at each switch on the path, in pu. Grey: before the fault; red: during. Green band: the allowed range.", "Điện áp pha thấp nhất tại mỗi dao trên đường đi, đơn vị pu. Xám: trước sự cố; đỏ: trong lúc sự cố. Dải xanh: khoảng cho phép.")}</p>
      <svg class="vchart" id="vchart" role="img" aria-label="Voltage along the path"></svg><p class="sub" id="vnote"></p>
      ${mathBox(B("Voltage sag and the allowed band", "Sụt áp và dải cho phép"), [["", `\\Delta V_\\phi = \\lvert \\underline{V}_\\phi^{\\,\\text{fault}} \\rvert - \\lvert \\underline{V}_\\phi^{\\,\\text{pre}} \\rvert`], [B("Allowed after restoration", "Cho phép sau khôi phục"), `${F.d2(C.v_min_pu)} \\le V \\le ${F.d2(C.v_max_pu)}\\ \\text{pu}`]], [], "")}
      <p class="sub">${B("The map's Voltage layer colours each zone by the lowest voltage at its switch.", "Lớp Điện áp trên bản đồ tô mỗi vùng theo điện áp thấp nhất tại dao của vùng.")}</p>`;
  }
  function drawProfile() {
    const svg = $("vchart"); if (!svg) return;
    const it = inc(), C = S.config, chain = chainTo(it.zone).filter(d => meas(d));
    const W = svg.clientWidth || 300, H = 150, L = 34, R = 10, T = 8, Bm = 22, w = W - L - R, h = H - T - Bm;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const pre = chain.map(d => vMinPre(meas(d))), dur = chain.map(d => vMin(meas(d))), show = stage >= 1;
    const lo = Math.min(...(show ? dur : pre), C.v_min_pu) - 0.03, hi = Math.max(...pre, C.v_max_pu) + 0.01;
    const X = i => L + (chain.length > 1 ? (w * i) / (chain.length - 1) : w / 2), Y = v => T + h - (h * (v - lo)) / (hi - lo);
    let g = `<rect class="band" x="${L}" y="${Y(C.v_max_pu)}" width="${w}" height="${Y(C.v_min_pu) - Y(C.v_max_pu)}"/>`;
    [C.v_min_pu, C.v_max_pu].forEach(v => { g += `<text x="${L - 4}" y="${Y(v) + 4}" text-anchor="end">${F.d2(v)}</text>`; });
    chain.forEach((d, i) => { g += `<line class="grid" x1="${X(i)}" y1="${T}" x2="${X(i)}" y2="${T + h}"/><text x="${X(i)}" y="${H - 6}" text-anchor="middle">${esc(d)}</text>`; });
    const line = (vals, cls) => `<path class="${cls}" d="${vals.map((v, i) => `${i ? "L" : "M"}${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join("")}"/>`;
    g += line(pre, "pre") + pre.map((v, i) => `<circle class="pp" cx="${X(i)}" cy="${Y(v)}" r="3"/>`).join("");
    if (show) g += line(dur, "dur") + dur.map((v, i) => `<circle class="pd" cx="${X(i)}" cy="${Y(v)}" r="3.4"/><text class="lab" x="${X(i) + (i === chain.length - 1 ? -5 : 5)}" y="${Y(v) + 13}" text-anchor="${i === chain.length - 1 ? "end" : "start"}">${F.d3(v)}</text>`).join("");
    svg.innerHTML = g;
    const k = dur.indexOf(Math.min(...dur));
    $("vnote").innerHTML = show ? B(`Lowest during the fault: ${F.d3(dur[k])} pu at ${esc(chain[k])}. The fault lies past the last switch on the path, so the sag is deepest there.`, `Thấp nhất lúc sự cố: ${F.d3(dur[k])} pu tại ${esc(chain[k])}. Sự cố nằm sau dao cuối trên đường đi, nên áp sụt sâu nhất ở đó.`) + " " + tag("sim") : B("Press Play: the red line appears once the fault starts.", "Bấm Chạy: đường đỏ hiện khi sự cố bắt đầu.");
  }
  function formulasHtml() {
    const it = inc(), C = S.config, pr = S.model.params, p = pred(), o = D.outage[p], key = Object.keys(S.derived.i_fault_bound_by_r || {}).find(k => parseFloat(k) === it.r_ohm);
    const r = D.restoration.find(x => x.fault_zone === p);
    return `<h3>${B("The formulas behind this replay", "Các công thức đằng sau lần phát lại này")}</h3><p>${B("Each one filled in with the chosen fault's numbers.", "Mỗi công thức thay bằng số của sự cố đang chọn.")}</p>`
      + mathBox(B("1. How much current the fault draws", "1. Sự cố kéo bao nhiêu dòng"), [["", `I_f \\approx \\dfrac{V}{\\lvert Z_{\\text{loop}}\\rvert + R_f}`]],
          [["V", B(`${F.n(C.v_phase)} V phase to ground (${C.base_kv} kV ÷ √3)`, `${F.n(C.v_phase)} V pha – đất (${C.base_kv} kV ÷ √3)`)], ["R_f", B("resistance at the fault", "điện trở tại chỗ sự cố")]],
          it.ftype === "SLG" && key && it.r_ohm >= 1 ? tx(`I_f \\le \\dfrac{V}{R_f} = \\dfrac{${tn(F.n(C.v_phase))}}{${tn(fmtR(it.r_ohm))}} = ${tn(F.n1(S.derived.i_fault_bound_by_r[key]))}\\ \\text{A}`, true) : `<span class="sub">${B(`R<sub>f</sub> = ${fmtR(it.r_ohm)} Ω: the line impedance sets the current.`, `R<sub>f</sub> = ${fmtR(it.r_ohm)} Ω: tổng trở đường dây quyết định dòng.`)}</span>`)
      + mathBox(B("2. What each switch turns into numbers", "2. Mỗi dao thành con số thế nào"), [["", `\\Delta I_\\phi = \\bigl\\lvert \\underline{I}_\\phi^{\\,\\text{fault}} - \\underline{I}_\\phi^{\\,\\text{pre}} \\bigr\\rvert,\\quad I_0 = \\tfrac13 \\lvert \\underline{I}_a + \\underline{I}_b + \\underline{I}_c \\rvert`],
          ["", `\\mathbf{x} \\in \\mathbb{R}^{${S.model.n_full}}\\ (${S.model.features_full.length}\\ ${tt("per switch", "mỗi dao")} \\times ${S.model.devices.length})`]], [], "")
      + mathBox(B("3. The fixed-threshold rule", "3. Luật ngưỡng cố định"), [["", `\\max(I_a, I_b, I_c) > ${C.fpi_phase_factor}\\, I_{pk} \\ \\lor\\ 3 I_0 > \\max(${C.fpi_ground_factor}\\, I_{pk},\\ ${C.fpi_ground_margin}\\, \\lvert 3 I_0 \\rvert_{pk})`]], [],
          `<span>${B(`Flags: ${it.fpi_flagged.length ? it.fpi_flagged.map(esc).join(", ") : "none"}; it blames ${esc(it.fpi)}.`, `Bật cờ: ${it.fpi_flagged.length ? it.fpi_flagged.map(esc).join(", ") : "không"}; quy cho ${esc(it.fpi)}.`)}</span>`)
      + mathBox(B("4. Trees into a probability", "4. Cây thành xác suất"), [["", `F_z = F_z^{(0)} + \\eta \\sum_{m=1}^{M} h_{m,z}(\\mathbf{x}),\\qquad p_z = \\dfrac{e^{F_z}}{\\sum_j e^{F_j}}`]],
          [["\\eta", B(`learning rate ${pr.learning_rate}`, `tốc độ học ${pr.learning_rate}`)], ["M", B(`rounds, at most ${pr.max_iter}; trees up to ${pr.max_leaf_nodes} leaves`, `số vòng, tối đa ${pr.max_iter}; mỗi cây tối đa ${pr.max_leaf_nodes} lá`)]],
          tx(it.ml_top.map(t => `p_{\\text{${t.zone}}} = ${F.d3(t.p)}`).join(",\\ ") + `\\ \\Rightarrow\\ \\hat z = \\text{${p}}`, true))
      + mathBox(B("5. Limits every switching plan must pass", "5. Giới hạn mọi phương án đóng cắt phải đạt"), [["", `${F.d2(C.v_min_pu)} - \\varepsilon \\le V \\le ${F.d2(C.v_max_pu)} + \\varepsilon,\\quad I \\le ${C.emergency_factor}\\, I_{\\text{norm}},\\quad ${tt("radial", "hình tia")}`]], [],
          r ? tx(`V \\in [${F.d3(+r.final_vmin_pu)},\\ ${F.d3(+r.final_vmax_pu)}]\\ \\text{pu},\\quad ${tt("overloads", "quá tải")} = ${r.final_overloads}`, true) : "", B(`After the plan for ${esc(p)}`, `Sau phương án cho ${esc(p)}`))
      + (o ? mathBox(B("6. Outage in kW·min", "6. Mất điện tính bằng kW·phút"), [["", `E = \\sum_i P_i\\,\\Delta t_i`]],
          [["P_i", B("kW without power during step i", "kW mất điện trong bước i")], ["\\Delta t_i", B(`minutes: automated ${D.timing.automated_min}, manual ${D.timing.manual_min}, repair ${D.timing.repair_min}`, `phút: tự động ${D.timing.automated_min}, thủ công ${D.timing.manual_min}, sửa chữa ${D.timing.repair_min}`)]],
          tx(`E_{\\text{auto}} = ${tn(F.n(o.kWmin_automated))},\\quad E_{\\text{manual}} = ${tn(F.n(o.kWmin_conventional))}\\ \\text{kW·min}`, true), B(`Plan for ${esc(p)}`, `Phương án cho ${esc(p)}`)) : "");
  }
  const QS = [
    { q: ["How often does the model name the right zone?", "Mô hình chỉ đúng vùng bao nhiêu lần?"], k: "mod", s: ["results/metrics.json", "fault_location.ml_full.accuracy", "fault_location.fpi_baseline.accuracy", "dataset.rows"],
      a: () => B(`${F.pct(S.metrics.fault_location.ml_full.accuracy)} of ${F.n(S.metrics.dataset.rows)} simulated faults, each tested on buses left out of training. The fixed-threshold rule gets ${F.pct(S.metrics.fault_location.fpi_baseline.accuracy)}.`,
        `${F.pct(S.metrics.fault_location.ml_full.accuracy)} trong ${F.n(S.metrics.dataset.rows)} sự cố mô phỏng, mỗi sự cố kiểm tra trên bus không dùng khi học. Luật ngưỡng cố định đạt ${F.pct(S.metrics.fault_location.fpi_baseline.accuracy)}.`) },
    { q: ["How far does a crew have to patrol?", "Đội sửa chữa phải tuần tra bao xa?"], k: "der", s: ["results/metrics.json", "patrol_kft.ml_full", "patrol_kft.fpi", "patrol_kft.no_location"],
      a: () => B(`On average ${F.d2(S.metrics.patrol_kft.ml_full)} kft with the model's zone, ${F.d2(S.metrics.patrol_kft.fpi)} kft with the fixed-threshold rule, ${F.d2(S.metrics.patrol_kft.no_location)} kft with no location.`,
        `Trung bình ${F.d2(S.metrics.patrol_kft.ml_full)} kft theo vùng của mô hình, ${F.d2(S.metrics.patrol_kft.fpi)} kft theo luật ngưỡng cố định, ${F.d2(S.metrics.patrol_kft.no_location)} kft khi không biết vị trí.`) },
    { q: ["When the model is wrong, where does it point?", "Khi sai, mô hình chỉ về đâu?"], k: "mod", s: ["results/error_analysis/error_analysis.json", "ml_errors", "faults", "ml_error_direction"],
      a: () => B(`Wrong on ${F.n(S.errors.ml_errors)} of ${F.n(S.errors.faults)} faults; ${F.pct(S.derived.ml_wrong_share_upstream)} of those misses name a zone upstream of the real one.`,
        `Sai ở ${F.n(S.errors.ml_errors)} trong ${F.n(S.errors.faults)} sự cố; ${F.pct(S.derived.ml_wrong_share_upstream)} số lần sai chỉ vào vùng phía nguồn của vùng thật.`) },
    { q: ["How weak a fault can it still find?", "Sự cố yếu tới mức nào còn tìm được?"], k: "mod", s: ["results/metrics.json", "fault_location.ml_full.slg_by_resistance", "fault_location.fpi_baseline.slg_by_resistance"],
      a: () => { const k = Object.keys(S.metrics.fault_location.ml_full.slg_by_resistance).sort((a, b) => parseFloat(a) - parseFloat(b)), lo = k[0], hi = k[k.length - 1], ml = S.metrics.fault_location.ml_full.slg_by_resistance, fp = S.metrics.fault_location.fpi_baseline.slg_by_resistance;
        return B(`Ground faults at ${fmtR(parseFloat(lo))} Ω: ${F.pct(ml[lo])} right; at ${fmtR(parseFloat(hi))} Ω: ${F.pct(ml[hi])} (fixed-threshold rule ${F.pct(fp[hi])}).`, `Chạm đất ${fmtR(parseFloat(lo))} Ω: đúng ${F.pct(ml[lo])}; ở ${fmtR(parseFloat(hi))} Ω: ${F.pct(ml[hi])} (luật ngưỡng cố định ${F.pct(fp[hi])}).`); } },
    { q: ["What if one switch stops reporting?", "Nếu một dao mất tín hiệu thì sao?"], k: "mod", s: ["results/metrics.json", "fault_location.ml_full.missing_sensor_accuracy"],
      a: () => B(`Accuracy falls to ${F.pct(S.derived.missing_worst[1])} without ${esc(S.derived.missing_worst[0])} (the worst case) and to ${F.pct(S.derived.missing_best[1])} without ${esc(S.derived.missing_best[0])} (the mildest).`,
        `Độ chính xác giảm còn ${F.pct(S.derived.missing_worst[1])} khi mất ${esc(S.derived.missing_worst[0])} (nặng nhất) và ${F.pct(S.derived.missing_best[1])} khi mất ${esc(S.derived.missing_best[0])} (nhẹ nhất).`) },
    { q: ["How much outage does automated switching save?", "Đóng cắt tự động giảm mất điện bao nhiêu?"], k: "der", s: ["results/metrics.json", "restoration.kWmin_reduction_pct_weighted_by_line_length", "restoration.timing_assumption_min"],
      a: () => { const t = S.metrics.restoration.timing_assumption_min; return B(`About ${S.metrics.restoration.kWmin_reduction_pct_weighted_by_line_length}% fewer kW-minutes over the feeder, assuming ${t.automated} min automated switching, ${t.manual} min manual switching and ${t.repair} min repair.`,
        `Khoảng ${S.metrics.restoration.kWmin_reduction_pct_weighted_by_line_length}% ít kW·phút hơn trên toàn tuyến, với giả định ${t.automated} phút đóng cắt tự động, ${t.manual} phút thủ công và ${t.repair} phút sửa chữa.`); } },
    { q: ["Does every restoration plan stay within the limits?", "Mọi phương án khôi phục có trong giới hạn?"], k: "sim", s: ["results/restoration.csv", "final_vmin_pu", "final_vmax_pu", "final_overloads", "radial"],
      a: () => B(`${S.metrics.restoration.all_final_states_within_limits ? "Yes" : "No"}: voltages stay between ${F.d3(S.derived.final_vmin_min)} and ${F.d3(S.derived.final_vmax_max)} pu, ${F.n(S.derived.final_overloads_total)} lines are overloaded, and every plan ${S.metrics.restoration.all_radial ? "stays" : "does not stay"} radial.`,
        `${S.metrics.restoration.all_final_states_within_limits ? "Có" : "Không"}: điện áp nằm trong ${F.d3(S.derived.final_vmin_min)} tới ${F.d3(S.derived.final_vmax_max)} pu, ${F.n(S.derived.final_overloads_total)} dây quá tải, và mọi phương án ${S.metrics.restoration.all_radial ? "vẫn" : "không còn"} hình tia.`) },
  ];
  const askHtml = () => `<h3>${B("Ask the study", "Hỏi nghiên cứu")}</h3><p>${B("Questions about the whole study. Each answer reads its numbers from the result files and names the file and the fields.", "Câu hỏi về toàn bộ nghiên cứu. Mỗi câu trả lời đọc số từ file kết quả và ghi rõ file, trường.")}</p>`
    + QS.map((x, i) => `<div class="q${openQ === String(i) ? " open" : ""}"><button type="button" data-q="${i}" aria-expanded="${openQ === String(i)}">${B(x.q[0], x.q[1])}<span class="chev" aria-hidden="true">›</span></button>${openQ === String(i) ? `<div class="ans"><p>${x.a()}</p><div class="stmt"><b>${esc(x.s[0])}</b> · ${x.s.slice(1).map(esc).join(", ")}</div><p style="margin-top:6px">${tag(x.k)}</p></div>` : ""}</div>`).join("");

  /* ---------- bottom: step, play, stages, outage over time ---------- */
  const logX = (t, T) => 100 * Math.log1p(t) / Math.log1p(T);
  function renderStep() {
    const it = inc(), p = pred(), t = typeName(it.ftype), ord = ordersFor(p);
    $("step-t").innerHTML = B(`Step ${stage + 1} of 6 · ${STAGES[stage].en}`, `Bước ${stage + 1} / 6 · ${STAGES[stage].vi}`);
    const notes = [
      B(`Normal supply from the substation through ${G.devices.length} switches. This fault happens at ${F.d2(it.load_mult)} × peak load; the feeder's peak load is ${F.n(D.metrics.total_kw)} kW. Every lit building is a load point. Press Play.`, `Cấp điện bình thường từ trạm qua ${G.devices.length} dao. Sự cố này xảy ra lúc tải bằng ${F.d2(it.load_mult)} × cao điểm; tải cao điểm của lưới là ${F.n(D.metrics.total_kw)} kW. Mỗi tòa nhà sáng đèn là một điểm tải. Bấm Chạy.`),
      B(`A ${t[0]} fault through ${fmtR(it.r_ohm)} Ω at bus ${esc(it.bus)}. Fault current runs from the substation along the bright path.`, `Sự cố ${t[1]} qua ${fmtR(it.r_ohm)} Ω tại bus ${esc(it.bus)}. Dòng sự cố chạy từ trạm theo đường sáng.`),
      B(`Each switch records currents and voltages before and during the fault: ${S.model.n_full} numbers in all. The columns grow with the change in current.`, `Mỗi dao ghi dòng và áp trước và trong lúc sự cố: tổng ${S.model.n_full} con số. Các cột cao dần theo mức thay đổi dòng.`),
      B(`The fixed-threshold rule flags ${it.fpi_flagged.length} switch${it.fpi_flagged.length === 1 ? "" : "es"} and blames the zone below the deepest: ${it.fpi === "none" ? "no answer" : esc(it.fpi)}.`, `Luật ngưỡng cố định bật cờ ${it.fpi_flagged.length} dao và quy cho vùng dưới dao sâu nhất: ${it.fpi === "none" ? "không có" : esc(it.fpi)}.`),
      B(`The model gives each zone a probability and names ${esc(p)} (p = ${F.d3(it.ml_top[0].p)}). ${p === it.zone ? "That is the right zone." : `The fault is in ${esc(it.zone)}: this answer is wrong.`}`, `Mô hình cho mỗi vùng một xác suất và chọn ${esc(p)} (p = ${F.d3(it.ml_top[0].p)}). ${p === it.zone ? "Đó là vùng đúng." : `Sự cố nằm ở ${esc(it.zone)}: câu trả lời này sai.`}`),
      (orderShown >= 0 && ord[orderShown] ? `${orderShown + 1}/${ord.length}: ${esc(ord[orderShown])}` : B(`The study's switching orders for zone ${esc(p)}, one at a time. Buildings go dark and come back as the orders run.`, `Các lệnh đóng cắt của nghiên cứu cho vùng ${esc(p)}, lần lượt từng lệnh. Nhà tắt đèn rồi sáng lại theo lệnh.`))
        + (p === it.zone ? "" : B(" The named zone is wrong, so a crew would find no fault there.", " Vùng được chọn sai, nên đội sửa chữa sẽ không thấy sự cố ở đó.")),
    ];
    $("step-n").innerHTML = notes[stage];
    $("stages").innerHTML = STAGES.map((s, i) => `<button type="button" role="tab" data-s="${i}" aria-selected="${i === stage}" class="${i < stage ? "done" : ""}"><span class="f"></span>${B(s.en, s.vi)}</button>`).join("");
    $("stages").querySelectorAll("[data-s]").forEach(b => b.addEventListener("click", () => go(+b.dataset.s)));
    $("play").setAttribute("aria-pressed", String(playing)); $("play").setAttribute("aria-label", playing ? "Pause" : "Play");
    $("play-ic").setAttribute("d", playing ? "M3 2h3.5v12H3zM9.5 2H13v12H9.5z" : "M3 2v12l11-6z");
    const o = D.outage[p];
    if (o) {
      const T = o.steps_automated[o.steps_automated.length - 1][0], Y = k => 46 - 42 * k / o.kw_total, s = o.steps_automated;
      const at = (steps, t) => { let k = steps[0][1]; steps.forEach(([t0, kw]) => { if (t >= t0) k = kw; }); return k; };
      const bars = Array.from({ length: 64 }, (_, i) => { const tt2 = Math.expm1((i + 0.5) / 64 * Math.log1p(T)), k = at(s, tt2); return `<rect x="${(i * 100 / 64 + 0.15).toFixed(2)}" y="${Y(k).toFixed(2)}" width="${(100 / 64 - 0.5).toFixed(2)}" height="${(46 - Y(k)).toFixed(2)}" fill="var(--accent)" opacity=".55"/>`; }).join("");
      let path = ""; const c = o.steps_conventional; for (let i = 0; i < c.length - 1; i++) path += `${i ? "L" : "M"}${logX(c[i][0], T)},${Y(c[i][1])}H${logX(c[i + 1][0], T)}`;
      $("hist").innerHTML = bars + `<path d="${path}V46" fill="none" stroke="var(--muted)" stroke-width="1" stroke-dasharray="3 2" vector-effect="non-scaling-stroke"/>`;
      $("axis").innerHTML = [0, D.timing.automated_min, 10, D.timing.manual_min, T].filter((v, i, a) => a.indexOf(v) === i).map((t2, i, a) => `<span style="left:${Math.min(97, Math.max(2, logX(t2, T)))}%">${t2}${i === a.length - 1 ? " min" : ""}</span>`).join("");
      const rp = D.restoration.find(x => x.fault_zone === p);
      $("hcap").innerHTML = B(`kW out, zone ${esc(p)} plan at peak load: bars automated, dashed manual (log time) · <b>${F.n(o.kWmin_automated)}</b> vs <b>${F.n(o.kWmin_conventional)}</b> kW·min${rp ? `, −${esc(rp.kWmin_reduction_pct)}%` : ""}`,
        `kW mất điện, phương án vùng ${esc(p)} ở tải cao điểm: cột tự động, nét đứt thủ công (thời gian log) · <b>${F.n(o.kWmin_automated)}</b> so với <b>${F.n(o.kWmin_conventional)}</b> kW·phút${rp ? `, giảm ${esc(rp.kWmin_reduction_pct)}%` : ""}`);
    }
  }
  let playing = false, playT = null;
  const dwell = () => stage === 5 ? 500 + 1400 * ordersFor(pred()).length + 3200 : [3400, 4600, 5400, 6000, 5600][stage];
  function setPlay(on) { playing = on; clearTimeout(playT); if (on) go(stage === 5 ? 0 : stage, true); else renderStep(); }
  function scheduleNext() {
    clearTimeout(playT);
    const ms = dwell(), f = document.querySelector(`#stages [data-s="${stage}"] .f`);
    if (f && !reduce) { f.style.transition = "none"; f.style.width = "0"; void f.offsetWidth; f.style.transition = `width ${ms}ms linear`; f.style.width = "100%"; }
    playT = setTimeout(() => { if (stage < 5) go(stage + 1, true); else setPlay(false); }, ms);
  }
  function go(s, auto) {
    if (!auto && playing) { playing = false; clearTimeout(playT); }
    stage = Math.max(0, Math.min(5, s)); layer = STAGES[stage].layer; orderShown = -1; if (tab === "read") renderTab();
    if (stage === 1 && !popFor) popFor = "fault";
    renderAll(true);
    if (SC && stage === 1 && auto) SC.flyTo("fault");
    if (SC && stage === 5 && auto) SC.home();
    if (playing) scheduleNext();
  }

  function renderLayers() {
    $("layers").innerHTML = LAYERS.map(([k, en, v]) => `<button type="button" role="tab" data-layer="${k}" aria-selected="${k === layer}">${B(en, v)}</button>`).join("");
    $("layers").querySelectorAll("[data-layer]").forEach(b => b.addEventListener("click", () => { layer = b.dataset.layer; renderLayers(); pinsContent(); paint3D(false); if (tab === "read") renderTab(); }));
  }
  function renderTitle() {
    const it = inc();
    $("st").innerHTML = `<span><span class="dot" style="background:var(--green)"></span>${B(`Replay of ${D.incidents.length} simulated faults`, `Phát lại ${D.incidents.length} sự cố mô phỏng`)}</span><span><span class="dot" style="background:var(--red)"></span>${esc(it.id)} · bus ${esc(it.bus)}</span><span style="color:var(--muted)">${B("Every value labelled with its source", "Mọi giá trị đều ghi nguồn")}</span>`;
    document.querySelectorAll("#scene-seg [data-scene]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.scene === root.dataset.scene)));
  }
  function renderAll(animate) { renderTitle(); renderLayers(); renderLeft(); renderDecide(); renderTab(); renderStep(); renderCard(); pinsContent(); paint3D(animate); }
  function choose(i) {
    cur = i; guess = null; selDev = null; openRow = null; popFor = stage >= 1 ? "fault" : null;
    $("inc-sel").value = String(i);
    try { const u = new URL(location.href); u.searchParams.set("inc", D.incidents[i].id); history.replaceState(null, "", u); } catch (e) {}
    go(playing ? 0 : stage);
  }

  /* ---------- the scene: build it, and rebuild it when the style changes ---------- */
  let building = null, sceneHook = null;
  async function setScene(style) {
    if (sceneHook) return sceneHook(style);
    root.dataset.scene = style; renderTitle();
    if (building) await building;
    if (SC) { SC.dispose(); SC = null; }
    $("loading").style.display = "";
    building = LabScene.create($("world"), { geo: G, theme: style, models: "../models/lab/", reduceMotion: reduce, onFrame,
      onPick: key => { if (!key) return; if (key === "fault") openCard("fault"); else selectDev(key, true); } })
      .then(api => { SC = api; $("loading").style.display = "none"; paint3D(false); })
      .catch(e => { console.warn("lab: 3D scene failed", e); $("loading").innerHTML = B("The 3D view could not start (WebGL or the model files did not load).", "Không mở được cảnh 3D (WebGL hoặc file mô hình không tải được)."); });
    await building; building = null;
  }

  /* ---------- start ---------- */
  const start = () => {
    S = window.STUDY;
    if (!S) { console.warn("lab: ../study/data.js did not load"); return; }
    const FEEDS = ((S.extensions && S.extensions.multi_feeder && S.extensions.multi_feeder.feeders) || []);
    const FEED = FEEDS.some(f => f.feeder === params.get("f")) ? params.get("f") : "ieee123";
    const fillFeeds = () => { const sel = $("feeder-sel");
      sel.innerHTML = FEEDS.map(f => `<option value="${esc(f.feeder)}">${esc(f.label.replace(/\s*\(.*\)$/, ""))} · ${f.head_kv_ll} kV${f.feeder === "ieee123" ? esc(tr(" · fault replay", " · phát lại sự cố")) : ""}</option>`).join("");
      sel.value = FEED; };
    fillFeeds(); rerender.push(fillFeeds);
    $("feeder-sel").addEventListener("change", e => { const u = new URL(location.href); if (e.target.value === "ieee123") u.searchParams.delete("f"); else u.searchParams.set("f", e.target.value); u.searchParams.delete("inc"); location.href = u.toString(); });
    if (FEED !== "ieee123" && window.LabFeeders) {
      window.LabFeeders.start({ root, B, tr, esc, F, $, store, reduce, rerender, setLang, themeLabel, barH, S, feed: FEED, openSheet, sheetOpen, setSceneHook: f => { sceneHook = f; } });
      return;
    }
    fetch("../monitor/data.json", { cache: "no-cache" }).then(r => r.json()).then(d => {
      D = d; G = D.geo; barH();
      G.zones.forEach(z => { ZC[z.name] = z.color; ZONES.push(z.name); });
      D.zones.forEach(z => { ZI[z.zone] = z; PAR[z.zone] = z.parent_zone || null; });
      $("world").append($("pins"), $("card"));
      const sel = $("inc-sel");
      sel.innerHTML = D.incidents.map((it, i) => `<option value="${i}">${esc(it.id)} · bus ${esc(it.bus)} · ${esc(it.ftype)} · ${fmtR(it.r_ohm)} Ω</option>`).join("");
      const wi = D.incidents.findIndex(x => x.id === params.get("inc")); if (wi >= 0) cur = wi; sel.value = String(cur);
      sel.addEventListener("change", e => choose(+e.target.value));
      const pickWhere = f => { const idx = D.incidents.map((x, i) => [x, i]).filter(([x]) => f(x)).map(([, i]) => i).filter(i => i !== cur); if (idx.length) choose(idx[Math.floor(Math.random() * idx.length)]); };
      $("pick-rand").addEventListener("click", () => pickWhere(() => true));
      $("pick-miss").addEventListener("click", () => pickWhere(x => x.ml_top[0].zone !== x.zone));
      $("pick-hif").addEventListener("click", () => pickWhere(x => x.ftype === "SLG" && x.r_ohm >= S.config.hif_arc_min_r));
      document.querySelectorAll("#tabs [data-tab], #rail [data-tab]").forEach(b => b.addEventListener("click", () => setTab(b.dataset.tab)));
      $("read-btn").addEventListener("click", () => setTab("read"));
      $("play").addEventListener("click", () => setPlay(!playing));
      $("z-in").addEventListener("click", () => SC && SC.zoom(0.7)); $("z-out").addEventListener("click", () => SC && SC.zoom(1.4));
      $("z-home").addEventListener("click", () => SC && SC.home()); $("z-top").addEventListener("click", () => SC && SC.topDown());
      document.querySelectorAll("#scene-seg [data-scene]").forEach(b => b.addEventListener("click", () => { store.set("shf-lab-scene", b.dataset.scene); setScene(b.dataset.scene); }));
      pinsSetup();
      rerender.push(() => renderAll(false));
      setLang(root.lang, false); themeLabel();
      setScene(root.dataset.scene || "night");
    }).catch(e => {
      console.warn("lab: ../monitor/data.json did not load", e);
      $("tabbody").innerHTML = B("The replay data could not be loaded. Open this page through a web server (GitHub Pages or <code>python -m http.server</code> in <code>docs/</code>).", "Không tải được dữ liệu phát lại. Hãy mở trang qua web server (GitHub Pages hoặc <code>python -m http.server</code> trong <code>docs/</code>).");
    });
  };
  setLang(root.lang, false); barH();
  if (window.STUDY) start(); else addEventListener("DOMContentLoaded", start);
})();
