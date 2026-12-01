/* Feeder lab, the other 11 test feeders (?f=<feeder>). Hand-written; nothing here is re-run.
   - drawing data: ../study/feeder_maps.json and ../study/feeder_details.json (scripts/export_feeder_maps.py,
     scripts/export_feeder_details.py, copied by scripts/build_study_site.py), counted per zone by
     ../study/feeder_stats.js (shared with /monitor/);
   - model results: window.STUDY.extensions.multi_feeder (../study/data.js, scripts/build_study_site.py);
   - fault replay: ../study/replay.json (scripts/multi_feeder_replay.py, research/multi-feeder-replay/PLAN.md): 40 seeded
     simulated faults per feeder, the readings at every measuring device, the FPI flags, the frozen IEEE 123 GBDT and GNN
     zone scores, and the study's isolation and restoration plan for every zone; the outage over time of each plan is
     added by scripts/build_study_site.py and checked there against the recorded kW-minutes;
   - the 3D scene: ../monitor/feeder3d.js, the Monitor's engine (Fusion and SolidWorks parts, underground cables).
   lab.js calls LabFeeders.start(ctx) with its language, theme and formatting helpers. */
(() => {
  "use strict";
  const ENGINE = "../monitor/feeder3d.js?v=20261128z";
  const ZPAL = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"];   // the engine's zone colours
  const VERD = { "Pass": ["Pass", "Đạt"], "Partial (phase only)": ["Partial (phase only)", "Một phần (chỉ pha)"] };
  const TYPE = { SLG: ["single line to ground", "chạm đất một pha"], LL: ["line to line", "ngắn mạch hai pha"], LLG: ["two lines to ground", "hai pha chạm đất"], "3PH": ["three-phase", "ngắn mạch ba pha"] };
  const STAGES = [["Before", "Trước", "zone"], ["Fault", "Sự cố", "state"], ["Readings", "Số đo", "current"], ["FPI rule", "Luật FPI", "fpi"], ["Model", "Mô hình", "model"], ["Restore", "Khôi phục", "state"]];
  const loadJs = src => new Promise((res, rej) => { const s = document.createElement("script"); s.src = src; s.onload = res; s.onerror = rej; document.head.appendChild(s); });
  /* the restoration script writes its orders in English; the Vietnamese view translates them (same patterns as the Monitor) */
  function orderVi(o) {
    let r;
    if ((r = o.match(/^Feeder-head recloser (\S+) trips and locks out \(fault in zone (\S+)\)\.$/))) return `Recloser đầu tuyến ${r[1]} cắt và khóa (sự cố trong vùng ${r[2]}).`;
    if ((r = o.match(/^Isolate: open (.+)\.$/))) return `Cô lập: mở ${r[1]}.`;
    if ((r = o.match(/^Re-close (\S+): zones (.+) restored\.$/))) return `Đóng lại ${r[1]}: các vùng ${r[2]} có điện lại.`;
    if ((r = o.match(/^Close tie (\S+) \(from adjacent feeder\): zones (.+) restored; (.+)\.$/))) return `Đóng dao liên lạc ${r[1]} (từ lưới bên cạnh): các vùng ${r[2]} có điện lại; ${r[3]}.`;
    if ((r = o.match(/^Close tie (\S+) \(from zone (\S+)\): zones (.+) restored; (.+)\.$/))) return `Đóng dao liên lạc ${r[1]} (từ vùng ${r[2]}): các vùng ${r[3]} có điện lại; ${r[4]}.`;
    if ((r = o.match(/^Still dark until repair: zones (.+)\.$/))) return `Còn mất điện tới khi sửa: vùng ${r[1]}.`;
    return o;
  }
  const hexMix = (a, b, t) => { const p = x => [1, 3, 5].map(i => parseInt(x.slice(i, i + 2), 16)), A = p(a), Bc = p(b); return "#" + A.map((v, i) => Math.round(v + (Bc[i] - v) * t).toString(16).padStart(2, "0")).join(""); };

  function start(c) {
    const { root, B, tr, esc, F, $, store, reduce, rerender, setLang, themeLabel, barH, S } = c, FEED = c.feed;
    root.dataset.mode = "feeder";
    const mf = (S.extensions && S.extensions.multi_feeder) || {}, b = (mf.feeders || []).find(f => f.feeder === FEED) || {};
    const trainLabel = ((mf.feeders || []).find(f => f.role === "train_cv") || {}).label || "IEEE 123-bus";
    let m = null, dt = null, api = null, building = null, layer = "zone", tab = "zone", selZone = null, popFor = null;
    let rep = null, conv = [], ri = 0, rstep = 0, guess = null, playing = false, playT = null;
    const FS = () => window.FeederStats;
    const SRC = {
      data: ["sim", "Data", "Dữ liệu", "from the OpenDSS test-feeder model", "từ mô hình lưới mẫu OpenDSS"],
      sim: ["sim", "Simulated", "Mô phỏng", "OpenDSS power flow of this test feeder during the replayed fault", "trào lưu OpenDSS của lưới mẫu này trong sự cố phát lại"],
      der: ["der", "Derived", "Suy ra", "computed from simulated or model values by a fixed rule", "tính từ số mô phỏng hoặc dữ liệu mô hình bằng luật cố định"],
      rule: ["rule", "Rule", "Luật", "the fixed-threshold fault passage indicator", "chỉ báo dòng sự cố theo ngưỡng cố định"],
      mod: ["mod", "Model", "Mô hình", `trained on ${trainLabel}, applied to this feeder with no further training; faults simulated in OpenDSS`, `học trên ${trainLabel}, áp thẳng sang lưới này không học thêm; sự cố mô phỏng bằng OpenDSS`],
    };
    const tag = k => `<span class="tag ${SRC[k][0]}" title="${esc(tr(SRC[k][3], SRC[k][4]))}"><i></i>${B(SRC[k][1], SRC[k][2])}</span>`;
    const zi = name => m.zones.findIndex(z => z.name === name);
    const zcol = name => ZPAL[Math.max(0, zi(name)) % ZPAL.length];
    const zoneSpan = z => `<b style="color:${zcol(z)}">${esc(z)}</b>`;
    const back = () => { const u = new URL(location.href); u.searchParams.delete("f"); u.searchParams.delete("inc"); return u.toString(); };
    const fmtR = r => (r < 1 ? String(r) : F.n(r));
    const phTxt = q => String(q).split("").map(ch => "abc"[+ch - 1] || ch).join("");

    /* ---------- the replay: one fault, six steps ---------- */
    const inc = () => conv[ri] || null;
    const pred = () => inc().gbdt_top[0][0];                         // the zone the GBDT names drives the plan, as on the Monitor
    const plan = () => rep.plans[pred()];
    const revealed = () => rstep >= 4 || !!guess;
    const dImax = q => Math.max(q.dIa, q.dIb, q.dIc), Imax = q => Math.max(q.Ia, q.Ib, q.Ic), vMinPre = q => Math.min(q.Vapre, q.Vbpre, q.Vcpre);
    function repState(z) {
      if (!rep || !inc() || rstep === 0) return "live";
      if (rstep < 5) return "dark";
      const p = pred(), pl = plan(); if (z === p) return "iso"; if ((pl.restored_by_tie || []).includes(z)) return "tie";
      return pl.dark_until_repair.includes(z) ? "dark" : "live";
    }
    const devFlag = d => inc().fpi_flagged.includes(d);
    const phaseRatio = d => { const r = (inc().ratios || {})[d]; return r && r[0] != null ? r[0] : null; };
    const groundRatio = d => { const r = (inc().ratios || {})[d]; return r && r[1] != null ? r[1] : null; };

    /* ---------- title, layers, rail ---------- */
    function renderTitle() {
      $("crumb").innerHTML = B(`${esc(m.label)} test feeder · ${b.head_kv_ll != null ? b.head_kv_ll : m.root_kv_ll} kV · ${m.hz} Hz · OpenDSS model`,
        `Lưới thử nghiệm ${esc(m.label)} · ${b.head_kv_ll != null ? b.head_kv_ll : m.root_kv_ll} kV · ${m.hz} Hz · mô hình OpenDSS`);
      if (rep && inc()) {
        const x = inc(), nc = rep.incidents_attempted - conv.length;
        $("st").innerHTML = `<span><span class="dot" style="background:var(--green)"></span>${B(`Replay of ${conv.length} simulated faults`, `Phát lại ${conv.length} sự cố mô phỏng`)}${nc ? B(` (${nc} of ${rep.incidents_attempted} did not converge)`, ` (${nc} / ${rep.incidents_attempted} không hội tụ)`) : ""}</span>`
          + `<span><span class="dot" style="background:var(--red)"></span>${esc(x.id)} · bus ${esc(x.bus)}</span>`
          + `<span><a href="${esc(back())}">${B("IEEE 123 replay", "Phát lại IEEE 123")}</a></span>`;
      } else {
        $("st").innerHTML = `<span><span class="dot" style="background:var(--amber)"></span>${B("No replay incidents on this feeder", "Lưới này không có sự cố phát lại")}</span>`
          + (b.events ? `<span><span class="dot" style="background:var(--accent)"></span>${B(`Model checked on ${F.n(b.events)} simulated faults`, `Mô hình được thử trên ${F.n(b.events)} sự cố mô phỏng`)}</span>` : "")
          + `<span><a href="${esc(back())}">${B("Replay faults on IEEE 123", "Xem phát lại sự cố trên IEEE 123")}</a></span>`;
      }
      document.querySelectorAll("#scene-seg [data-scene]").forEach(x => x.setAttribute("aria-pressed", String(x.dataset.scene === root.dataset.scene)));
    }
    const layers = () => rep
      ? [["zone", "Zones", "Vùng"], ["state", "Energized", "Có điện"], ["current", "Current change", "Thay đổi dòng"], ["fpi", "FPI flags", "Cờ FPI"], ["model", "Model", "Mô hình"], ["acc", "Model accuracy", "Độ chính xác"]]
      : [["zone", "Zones", "Vùng"], ["state", "Energized", "Có điện"], ["acc", "Model accuracy", "Độ chính xác"]];
    /* each method on this feeder, in detail (../study/feeder_eval.js reads b.detail from data.js) */
    const det = b.detail || null, FE = () => window.FeederEval, EVC = { fpi: "var(--muted)", gbdt: "var(--accent)", gnn: "var(--fg2)", grid: "var(--line)", text: "var(--muted)" };
    const accOf = z => det ? ((det.gbdt || {}).by_zone || {})[z] : null;
    const accRows = name => { if (!det || !FE()) return ""; const zz = FE().zone(det, name), f = v => v == null ? "–" : F.pct(v);
      return `<dt>${B("Right zone here: FPI · GBDT · GNN", "Đúng vùng ở đây: FPI · GBDT · GNN")}</dt><dd>${f(zz.acc.fpi)} · ${f(zz.acc.gbdt)} · ${f(zz.acc.gnn)}</dd>
        <dt>${B("All faults, this zone's device missing", "Mọi sự cố, thiếu thiết bị đo của vùng")}</dt><dd>${f(zz.miss.fpi)} · ${f(zz.miss.gbdt)} · ${f(zz.miss.gnn)}</dd>`; };
    function renderLayers() {
      $("layers").innerHTML = layers().map(([k, en, v]) => `<button type="button" role="tab" data-layer="${k}" aria-selected="${k === layer}">${B(en, v)}</button>`).join("");
      $("layers").querySelectorAll("[data-layer]").forEach(x => x.addEventListener("click", () => { layer = x.dataset.layer; renderLayers(); paint(); if (tab === "read") renderTab(); }));
    }
    const TABS = () => (rep ? [["fault", "Fault", "Sự cố", '<path d="M13 3L5 14h6l-1 7 8-11h-6z"/>']] : []).concat([["zone", "Zone", "Vùng", '<rect x="4" y="4" width="16" height="16" rx="2"/><path d="M4 12h16M12 4v16"/>'],
      ["feeder", "Feeder", "Lưới", '<path d="M4 18h16M7 18V8l5-4 5 4v10"/>'], ["model", "Model", "Mô hình", '<path d="M5 19V9M12 19V5M19 19v-7"/>'], ["read", "How to read", "Cách đọc", '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.5"/>']]);
    function renderRail() {
      $("tabs").innerHTML = TABS().map(([k, en, v]) => `<button type="button" role="tab" data-tab="${k}">${B(en, v)}</button>`).join("");
      $("rail").innerHTML = TABS().map(([k, en, v, ic]) => `<button type="button" data-tab="${k}" title="${esc(tr(en, v))}"><svg viewBox="0 0 24 24" aria-hidden="true">${ic}</svg><span class="sr">${B(en, v)}</span></button>`).join("");
      document.querySelectorAll("#tabs [data-tab], #rail [data-tab]").forEach(x => x.addEventListener("click", () => setTab(x.dataset.tab)));
      const rb = $("read-btn"); if (rb && !rb.dataset.on) { rb.dataset.on = "1"; rb.addEventListener("click", () => setTab("read")); }
    }

    /* ---------- left: the zones, or during a replay the measuring devices and what they read ---------- */
    function renderLeft() {
      const all = FS().zoneStats(m, dt, null), ug = FS().ugCount(m, dt, null);
      if (rep && inc()) { renderLeftRep(); return; }
      $("h-sw").innerHTML = B("Zones", "Các vùng");
      $("sw-n").innerHTML = B(`${m.zones.length} zones`, `${m.zones.length} vùng`);
      $("fsum").innerHTML = `<dt>${B("Head", "Đầu tuyến")}</dt><dd>${b.head_kv_ll != null ? b.head_kv_ll : m.root_kv_ll} kV · ${m.hz} Hz</dd>
        <dt>${B("Buses drawn", "Bus vẽ")}</dt><dd>${F.n(m.buses_drawn)} / ${F.n(m.buses_in_model)}</dd>
        <dt>${B("Line sections", "Đoạn nối")}</dt><dd>${F.n(m.edges.length)}</dd>
        <dt>${B("Load points", "Điểm tải")}</dt><dd>${F.n(all.loads.length)}${b.nominal_kw != null ? ` · ${F.n(b.nominal_kw)} kW` : ""}</dd>
        <dt>${B("Sw · Reg · Xfmr", "Dao · ĐA · MBA")}</dt><dd>${all.S} · ${all.R} · ${all.T}</dd>${ug ? `<dt>${B("Underground", "Cáp ngầm")}</dt><dd>${F.n(ug)} ${B("sections", "đoạn")}</dd>` : ""}`;
      $("sw-sub").innerHTML = B("A zone is the stretch of feeder between measuring devices. Click one to fly to it.", "Vùng là đoạn lưới giữa các thiết bị đo. Bấm một vùng để bay tới.");
      $("tree").innerHTML = m.zones.map((z, i) => { const q = FS().zoneStats(m, dt, i);
        return `<li><button type="button" data-z="${esc(z.name)}" aria-current="${z.name === selZone}"><span class="t" style="background:${ZPAL[i % ZPAL.length]}"></span><span>${esc(z.name)}</span>
          <span class="k">${z.parent ? B(`from ${esc(z.parent)}`, `từ ${esc(z.parent)}`) : B("from the substation", "từ trạm")} · ${B(`${F.n(q.loads.length)} load points`, `${F.n(q.loads.length)} điểm tải`)}</span>
          <span class="v">${F.n(z.kw)} kW<small>${z.kv_ll} kV</small></span></button></li>`; }).join("");
      $("tree").querySelectorAll("[data-z]").forEach(x => x.addEventListener("click", () => selectZone(x.dataset.z, true)));
    }
    function renderLeftRep() {
      const x = inc(), t = TYPE[x.ftype] || [x.ftype, x.ftype], pf = rep.fpi_rule.phase_factor, opened = rstep === 5 ? plan().opened : [];
      $("h-sw").innerHTML = B("Measuring devices", "Thiết bị đo");
      $("sw-n").innerHTML = B(`${rep.zones.length} devices`, `${rep.zones.length} thiết bị`);
      $("fsum").innerHTML = `<dt>Bus</dt><dd>${esc(x.bus)}</dd><dt>${B("Type", "Loại")}</dt><dd>${esc(x.ftype)} · ${B(t[0], t[1])} · ${B("phase", "pha")} ${phTxt(x.phases)}</dd>
        <dt>${B("Resistance", "Điện trở")}</dt><dd>${fmtR(x.r_ohm)} Ω</dd><dt>${B("Load", "Tải")}</dt><dd>${F.d3(x.load_mult)} × ${B("nominal", "định mức")}</dd>
        <dt>${B("Zone", "Vùng")}</dt><dd>${revealed() ? zoneSpan(x.zone) : B("hidden until you decide", "ẩn tới khi bạn chọn")}</dd>`;
      $("sw-sub").innerHTML = rstep >= 1 ? B(`Largest change in phase current. Bar: phase current against ${pf}× its pre-fault value (the mark).`, `Mức thay đổi dòng pha lớn nhất. Thanh: dòng pha so với ${pf}× giá trị trước sự cố (vạch).`)
        : B("Lowest phase voltage before the fault.", "Điện áp pha thấp nhất trước sự cố.");
      const order = [], kids = z => rep.zones.filter(q => q.parent_zone === z).map(q => q.zone);
      const walk = (z, dep) => { order.push([z, dep]); kids(z).forEach(k => walk(k, dep + 1)); };
      rep.zones.filter(q => !q.parent_zone).forEach(q => walk(q.zone, 0));
      $("tree").innerHTML = order.map(([d, dep]) => {
        const q = x.meas[d], zr = rep.zones.find(z => z.zone === d), pr = phaseRatio(d), ratio = pr != null ? pr / pf : 0;
        const cls = opened.includes(d) ? "open" : (rstep >= 4 && d === pred()) ? "pred" : (rstep >= 3 && devFlag(d)) ? "flag" : "";
        return `<li><button type="button" class="d${Math.min(dep, 3)}" data-z="${esc(d)}" aria-current="${d === selZone}"><span class="t ${cls}"></span><span>${esc(d)}</span>
          <span class="v">${rstep >= 1 ? `${F.n(dImax(q))}<small>A</small>` : `${F.d3(vMinPre(q))}<small>pu</small>`}</span><span class="k">${esc(zr ? zr.line : "")} · ${zr && zr.parent_zone ? B(`after ${esc(zr.parent_zone)}`, `sau ${esc(zr.parent_zone)}`) : B("feeder head", "đầu tuyến")}</span>
          ${rstep >= 1 ? `<span class="thr${ratio > 1 ? " over" : ""}"><i style="width:${Math.min(100, 50 * ratio).toFixed(1)}%"></i></span>` : ""}</button></li>`;
      }).join("");
      $("tree").querySelectorAll("[data-z]").forEach(x2 => x2.addEventListener("click", () => selectZone(x2.dataset.z, true)));
    }

    /* ---------- right top: the model on this feeder, or during a replay "which zone?" ---------- */
    function renderModel() {
      if (rep && inc()) { renderDecide(); return; }
      const rows = [[["All faults", "Mọi sự cố"], "fpi_acc", "gbdt_acc", "gnn_acc"], [["Single-line-to-ground", "Chạm đất một pha"], null, "gbdt_slg", "gnn_slg"],
        [["Ground fault 400 Ω", "Chạm đất 400 Ω"], "fpi_slg400", "gbdt_slg400", "gnn_slg400"], [["One sensor missing", "Thiếu 1 cảm biến"], null, "gbdt_miss", "gnn_miss"]];
      const bar = (cls, name, v) => v == null ? "" : `<div class="b ${cls}"><span>${name}</span><i><b style="width:${(100 * v).toFixed(1)}%"></b></i><span>${F.pct(v)}</span></div>`;
      $("decide").innerHTML = `<div class="ph"><h2>${B("Which zone holds the fault?", "Sự cố nằm ở vùng nào?")}</h2>${tag("mod")}</div>`
        + (b.events ? `<p class="sub">${B(`How often each method names the right zone, over ${F.n(b.events)} simulated faults${b.fault_buses != null ? ` on ${F.n(b.fault_buses)} buses` : ""}. Chance: ${F.pct(b.chance)}.`,
          `Tỉ lệ mỗi cách chỉ đúng vùng, trên ${F.n(b.events)} sự cố mô phỏng${b.fault_buses != null ? ` ở ${F.n(b.fault_buses)} bus` : ""}. Đoán bừa: ${F.pct(b.chance)}.`)}</p>
          <div class="mbars">${rows.map(([l, a, g, n]) => `<div class="mbar"><h4>${B(...l)}</h4>${bar("fpi", "FPI", a ? b[a] : null)}${bar("gbdt", "GBDT", b[g])}${bar("gnn", "GNN", b[n])}</div>`).join("")}</div>
          <p class="sub">${B("Verdict of the study", "Kết luận của nghiên cứu")}: <b>${esc(VERD[b.verdict] ? tr(...VERD[b.verdict]) : (b.verdict || ""))}</b>. ${B("FPI: the fixed-threshold rule. GBDT and GNN: the models, applied with no further training.", "FPI: luật ngưỡng cố định. GBDT và GNN: hai mô hình, áp thẳng không học thêm.")}</p>`
        : `<p class="sub">${B("This feeder has no model evaluation in the study's results.", "Lưới này không có kết quả đánh giá mô hình trong kết quả nghiên cứu.")}</p>`);
    }
    function renderDecide() {
      const x = inc(), box = $("decide");
      let h = `<div class="ph" style="padding:0"><h2>${B("Which zone holds the fault?", "Sự cố nằm ở vùng nào?")}</h2><span>${revealed() ? tag("mod") : B("your call first", "bạn đoán trước")}</span></div>`;
      h += `<div class="zchips" role="group" aria-label="Your answer">${rep.zones.map(z => `<button type="button" class="zchip" data-guess="${esc(z.zone)}" aria-pressed="${z.zone === guess}"><i style="background:${zcol(z.zone)}"></i>${esc(z.zone)}</button>`).join("")}</div>`;
      if (!revealed()) h += `<p class="sub">${B("Read the devices (steps 3 and 4 help), then pick a zone. The answer opens when you pick, or at the Model step.", "Đọc số đo các thiết bị (bước 3 và 4 sẽ giúp), rồi chọn một vùng. Đáp án hiện khi bạn chọn, hoặc tới bước Mô hình.")}</p>`;
      else {
        h += `<ul class="rank">${x.gnn_top.map(([z, p], i) => `<li><span class="ic" style="background:${zcol(z)}">${esc(z.replace(/\D/g, ""))}</span><span>${esc(z)} <span class="tag">GNN</span><span class="bar"><i style="width:${(100 * p).toFixed(1)}%;background:${z === x.zone ? "var(--green)" : i ? "var(--muted)" : "var(--accent)"}"></i></span></span><span class="pv">${F.d3(p)}</span></li>`).join("")}</ul>`;
        const row = (who, z, k) => { const none = !z || z === "none", right = z === x.zone; return `<div class="vrow"><span class="who">${who}</span><span>${none ? B("no flag", "không cờ") : zoneSpan(z)} ${k ? tag(k) : ""} <span class="${right ? "ok" : "no"}">${right ? B("right", "đúng") : B("wrong", "sai")}</span></span><span class="kft"></span></div>`; };
        h += `<div class="verd">${guess ? row(B("You", "Bạn"), guess) : ""}${row(B("FPI rule", "Luật FPI"), x.fpi, "rule")}${row("GBDT", x.gbdt_top[0][0], "mod")}${row("GNN", x.gnn_top[0][0], "mod")}
          <div class="vrow"><span class="who">${B("Answer", "Đáp án")}</span><span>${zoneSpan(x.zone)} ${tag("sim")}</span><span class="kft"></span></div></div>
          <p class="sub">${B("GNN gives each zone a probability (above, top three). GBDT gives each zone a log-odds score; the zone with the highest score is its answer, and the restoration plan follows it.", "GNN cho mỗi vùng một xác suất (ở trên, ba vùng đầu). GBDT cho mỗi vùng một điểm log-odds; vùng điểm cao nhất là câu trả lời, và phương án khôi phục theo vùng đó.")}</p>`;
      }
      box.innerHTML = h;
      box.querySelectorAll("[data-guess]").forEach(x2 => x2.addEventListener("click", () => { guess = x2.dataset.guess; renderAll(); }));
    }

    /* ---------- right bottom: fault, zone, feeder, model tabs ---------- */
    function setTab(t) { tab = t; renderTab(); }
    /* "How to read" tab (AGENTS.md rule 9): words only; follows the map layer */
    const LAYER_READ = {
      zone: ["Each switching zone has its own colour.", "Mỗi vùng đóng cắt một màu."],
      state: ["Bright lines and lit buildings have power; dark ones do not. During a replay this follows the switching orders.", "Đường sáng và nhà sáng đèn là có điện; đường tối, nhà tắt đèn là mất điện. Khi phát lại, lớp này chạy theo lệnh thao tác."],
      current: ["Zones run from grey to red with the largest change in phase current at their measuring device.", "Vùng đi từ xám tới đỏ theo mức thay đổi dòng pha lớn nhất ở thiết bị đo của vùng."],
      fpi: ["Amber zones: their device was flagged by the fixed-threshold rule.", "Vùng màu hổ phách: thiết bị của vùng bị luật ngưỡng cố định bật cờ."],
      model: ["Blue is the zone GBDT names, green the zone that holds the fault; one zone in both colours means GBDT is right.", "Xanh dương là vùng GBDT chọn, xanh lá là vùng có sự cố thật; một vùng mang cả hai nghĩa là GBDT đúng."],
      acc: ["Each zone is coloured by the share of its simulated faults that GBDT places in the right zone: red low, amber middle, green high.", "Mỗi vùng tô theo tỉ lệ sự cố mô phỏng của vùng được GBDT xếp đúng: đỏ là thấp, vàng cam ở giữa, xanh lá là cao."],
    };
    function readHtml() {
      const L = layers().find(q => q[0] === layer) || layers()[0], lr = LAYER_READ[layer] || LAYER_READ.zone;
      const li = (en, vi) => `<li>${B(en, vi)}</li>`;
      return `<h3>${B("How to read this screen", "Cách đọc màn hình này")}</h3><ul class="readlist">
        ${li("The town, hills and trees are illustration: the test feeder has no real location. The lines are the feeder drawn from its OpenDSS bus coordinates; buildings are load points.", "Thị trấn, đồi và cây chỉ để minh họa: lưới thử không có vị trí thật. Đường dây là lưới vẽ theo tọa độ bus trong OpenDSS; nhà là điểm tải.")}
        <li>${B(`<b>Map layer now: ${L[1]}.</b> `, `<b>Lớp bản đồ đang xem: ${L[2]}.</b> `)}${B(lr[0], lr[1])}</li>
        ${li("The models here are the feeder-independent ones (per-node GBDT and a graph network), trained only on IEEE 123 and run on this feeder unchanged.", "Mô hình ở đây là các mô hình độc lập lưới (GBDT theo nút và mạng đồ thị), chỉ học trên IEEE 123 và chạy nguyên trên lưới này.")}
        ${rep ? li("Bottom: the replay steps; Play runs them. The small chart is kW without power over time after the fault, on a log time axis: bars with automated switching, dashed line with manual switching, for the plan of the zone GBDT names.", "Dưới cùng: các bước phát lại; bấm Chạy để chạy hết. Biểu đồ nhỏ là kW mất điện theo thời gian sau sự cố, trục thời gian log: cột là đóng cắt tự động, nét đứt là bằng tay, theo phương án của vùng mà GBDT chọn.") : ""}
        ${li("Every value carries a tag: Simulated (an OpenDSS result), Derived (computed from simulated values), Model, or Rule.", "Mỗi giá trị có nhãn: Mô phỏng (kết quả OpenDSS), Suy ra (tính từ số mô phỏng), Mô hình, hoặc Luật.")}
      </ul>`;
    }
    function faultHtml() {
      const x = inc(), r = rep, st = rstep, p = pred(), pl = plan(), head = r.zones[0].zone, pf = r.fpi_rule.phase_factor, gf = r.fpi_rule.ground_factor;
      let h = `<p class="big2">${B(`Step ${st + 1}: ${STAGES[st][0]}`, `Bước ${st + 1}: ${STAGES[st][1]}`)}</p>`;
      if (st === 0) {
        const bc = r.base_case;
        h += `<p>${B("The feeder runs normally; every zone is energized.", "Lưới chạy bình thường; mọi vùng có điện.")} ${tag("sim")}</p><dl class="fsum zd">
          <dt>${B("Normal state, same check as restoration", "Trạng thái bình thường, cùng phép kiểm như khôi phục")}</dt><dd>${bc.ok ? B("passes", "đạt") : `<span class="no">${B("fails", "không đạt")}</span>`}</dd>
          <dt>${B("Voltage range (pu)", "Dải điện áp (pu)")}</dt><dd>${F.d3(bc.vmin_pu)}–${F.d3(bc.vmax_pu)}</dd>
          <dt>${B("Lines over the emergency rating", "Đường dây quá dòng khẩn cấp")}</dt><dd>${F.n(bc.overloaded_lines)}</dd>
          <dt>${B("Tie switches in the model", "Dao liên lạc trong mô hình")}</dt><dd>${Object.keys(r.ties).length || B("none", "không có")}</dd></dl>`
          + (bc.ok ? "" : `<p class="sub">${B(`This published test feeder is already outside ANSI C84.1 Range A (${r.limits.v_min_pu}–${r.limits.v_max_pu} pu)${bc.overloaded_lines ? " or over an emergency rating" : ""} before any fault, so restoration here uses the rule "no worse than normal": a tie may close only if no node and no line ends up worse than in this normal state.`,
            `Lưới mẫu đã công bố này nằm ngoài dải ANSI C84.1 Range A (${r.limits.v_min_pu}–${r.limits.v_max_pu} pu)${bc.overloaded_lines ? " hoặc quá dòng khẩn cấp" : ""} ngay khi chưa có sự cố, nên khôi phục ở đây dùng luật "không làm xấu đi": dao liên lạc chỉ được đóng khi không nút nào và không dây nào tệ hơn lúc bình thường.`)}</p>`);
      } else if (st === 1) {
        const t = TYPE[x.ftype] || [x.ftype, x.ftype];
        h += `<p>${B(`Recloser ${esc(head)} trips and locks out: the whole feeder is dark.`, `Recloser ${esc(head)} cắt và khóa: toàn tuyến mất điện.`)} ${tag("sim")}</p><dl class="fsum zd">
          <dt>${B("Fault bus", "Bus sự cố")}</dt><dd>${esc(x.bus)}</dd><dt>${B("Type, phases", "Loại, pha")}</dt><dd>${esc(x.ftype)} · ${B(t[0], t[1])} · ${phTxt(x.phases)}</dd>
          <dt>${B("Fault resistance", "Điện trở sự cố")}</dt><dd>${fmtR(x.r_ohm)} Ω</dd><dt>${B("Load level", "Mức tải")}</dt><dd>${F.d3(x.load_mult)} × ${B("nominal", "định mức")}</dd>
          <dt>${B("Zone", "Vùng")}</dt><dd>${revealed() ? zoneSpan(x.zone) : B("hidden until the Model step", "ẩn tới bước Mô hình")}</dd></dl>`;
      } else if (st === 2) {
        const devs = r.zones.map(z => z.zone).sort((a, c2) => dImax(x.meas[c2]) - dImax(x.meas[a]));
        h += `<p class="sub">${B("Readings during the fault at every measuring device, with noise as in the study; largest current change first. Click a row for every value.", "Số đo trong lúc sự cố ở mọi thiết bị đo, có nhiễu như trong nghiên cứu; thay đổi dòng lớn nhất ở trên. Bấm một dòng để xem mọi giá trị.")} ${tag("sim")}</p>
          <div class="tw"><table class="sh-t"><thead><tr><th>${B("Device", "Thiết bị")}</th><th class="r">ΔI max (A)</th><th class="r">I max (A)</th><th class="r">V min (pu)</th><th class="r">${B("Phase ratio", "Tỉ số pha")}</th></tr></thead><tbody>${devs.map(d => { const q = x.meas[d], pr = phaseRatio(d);
            return `<tr class="rowlink" data-dev="${esc(d)}" tabindex="0"><td class="mono">${esc(d)}</td><td class="r">${F.n(dImax(q))}</td><td class="r">${F.n(Imax(q))}</td><td class="r">${F.d3(Math.min(q.Va, q.Vb, q.Vc))}</td><td class="r">${pr != null ? F.d2(pr) : "–"}</td></tr>`; }).join("")}</tbody></table></div>`;
      } else if (st === 3) {
        h += `<dl class="fsum zd"><dt>${B("Devices flagged", "Thiết bị bật cờ")}</dt><dd>${x.fpi_flagged.map(esc).join(", ") || B("none", "không có")}</dd>
          <dt>${B("Zone the rule blames", "Vùng luật chỉ ra")}</dt><dd>${x.fpi === "none" ? B("none", "không có") : zoneSpan(x.fpi)} ${tag("rule")}</dd></dl>
          <p class="sub">${B(`A device flags when its largest phase current during the fault exceeds ${pf}× its largest pre-fault phase current, or the residual change 3|ΔI₀| exceeds ${gf}× that same current. The rule names the zone below the deepest flagged device.`,
            `Thiết bị bật cờ khi dòng pha lớn nhất trong sự cố vượt ${pf}× dòng pha lớn nhất trước sự cố, hoặc thay đổi thứ tự không 3|ΔI₀| vượt ${gf}× dòng đó. Luật chọn vùng dưới thiết bị bật cờ sâu nhất.`)}</p>`;
      } else if (st === 4) {
        const ok = z => z === x.zone ? `<span class="ok">${B("right", "đúng")}</span>` : `<span class="no">${B("wrong", "sai")}</span>`;
        h += `<dl class="fsum zd"><dt>${B("Zone that holds the fault", "Vùng có sự cố thật")}</dt><dd>${zoneSpan(x.zone)} ${tag("sim")}</dd>
          <dt>GBDT ${B("(score, top 3)", "(điểm, 3 vùng đầu)")}</dt><dd>${x.gbdt_top.map(q => `${esc(q[0])} ${F.d2(q[1])}`).join(" · ")} · ${ok(x.gbdt_top[0][0])}</dd>
          <dt>GNN ${B("(probability, top 3)", "(xác suất, 3 vùng đầu)")}</dt><dd>${x.gnn_top.map(q => `${esc(q[0])} ${F.pct(q[1])}`).join(" · ")} · ${ok(x.gnn_top[0][0])}</dd>
          <dt>${B("FPI rule", "Luật FPI")}</dt><dd>${x.fpi === "none" ? B("no flag", "không cờ") : esc(x.fpi)} · ${ok(x.fpi)}</dd></dl>
          <p class="sub">${B(`The GBDT score is a per-zone log-odds, not a probability. Both models were trained on ${esc(trainLabel)} and run here unchanged; the 0.90 confidence rule of IEEE 123 does not apply.`, `Điểm GBDT là log-odds theo vùng, không phải xác suất. Cả hai mô hình học trên ${esc(trainLabel)} và chạy nguyên ở đây; quy tắc độ tự tin 0,90 của IEEE 123 không áp dụng.`)} ${tag("mod")}</p>`;
      } else {
        h += `<ol class="orders">${pl.steps.map((o, i) => `<li><span class="k">${i + 1}</span><span>${B(esc(o), esc(orderVi(o)))}</span></li>`).join("")}</ol>
          <dl class="fsum zd"><dt>${B("Dark until repair", "Mất điện tới khi sửa")}</dt><dd>${pl.dark_until_repair.map(esc).join(", ")} · ${F.n(pl.kw_dark_until_repair)} kW</dd>
          <dt>${B("Outage kW·min, automated / manual (assumed timing)", "kW·phút mất điện, tự động / thủ công (giả định thời gian)")}</dt><dd>${F.n(pl.kWmin_automated)} / ${F.n(pl.kWmin_conventional)}</dd>
          <dt>${B("Final voltage (pu)", "Điện áp sau cùng (pu)")}</dt><dd>${F.d3(pl.final_vmin_pu)}–${F.d3(pl.final_vmax_pu)}</dd>
          <dt>${B("Power flows run / rejected", "Trào lưu chạy / bị loại")}</dt><dd>${pl.power_flow_checks} / ${pl.power_flow_rejected}</dd>
          <dt>${B("Ties closed", "Dao liên lạc đóng")}</dt><dd>${pl.closed_ties.map(esc).join(", ") || B("none", "không có")}</dd></dl>
          ${p !== x.zone ? `<p class="no">${B(`GBDT named zone ${esc(p)}, but the fault is in zone ${esc(x.zone)}: the isolation misses it and a patrol of ${esc(p)} finds nothing.`, `GBDT chọn vùng ${esc(p)}, nhưng sự cố ở vùng ${esc(x.zone)}: cô lập trượt và tuần tra vùng ${esc(p)} không thấy gì.`)}</p>` : ""}
          <p class="sub">${B("Orders as the study's restoration algorithm writes them, for the zone GBDT names, at nominal load. A tie closes only if a power flow keeps every energized node in Range A and every line under its emergency rating.", "Lệnh viết như thuật toán khôi phục của nghiên cứu ghi, cho vùng GBDT chọn, ở tải định mức. Dao liên lạc chỉ đóng khi trào lưu giữ mọi nút có điện trong Range A và mọi dây dưới dòng khẩn cấp.")} ${tag("sim")}</p>`;
      }
      return h;
    }
    function zoneHtml() {
      const i = zi(selZone), z = m.zones[i]; if (!z) return `<p class="sub">${B("Pick a zone on the map or in the list.", "Chọn một vùng trên bản đồ hoặc trong danh sách.")}</p>`;
      const q = FS().zoneStats(m, dt, i), ph = FS().phaseCounts(m, dt, i), ug = FS().ugCount(m, dt, i), top = FS().topLoads(q.loads, 8);
      const kids = FS().childZones(m, z);
      return `<div class="sub">${B(`Zone ${i + 1} of ${m.zones.length}`, `Vùng ${i + 1} / ${m.zones.length}`)} <button type="button" class="xbtn" data-znav="-1" aria-label="Previous zone">‹</button><button type="button" class="xbtn" data-znav="1" aria-label="Next zone">›</button> ${tag("data")}</div>
        <p class="big2">${esc(z.name)}</p><p>${B(`${F.n(z.kw)} kW of load at ${z.kv_ll} kV`, `${F.n(z.kw)} kW tải ở ${z.kv_ll} kV`)}</p>
        <div class="acts">${rep && inc() ? `<button type="button" class="abtn p" data-act="readings">${B("See readings in this fault", "Xem số đo trong sự cố này")}</button>` : ""}<button type="button" class="abtn${rep && inc() ? "" : " p"}" data-act="sheet">${B("Open every value", "Mở đầy đủ số liệu")}</button></div>
        <dl class="fsum zd"><dt>${B("Path from the substation", "Đường cấp từ trạm")}</dt><dd>${FS().zonePath(m, z).map(esc).join(" › ")}</dd>
          <dt>${B("Child zones", "Vùng con")}</dt><dd>${kids.map(esc).join(", ") || B("none", "không có")}</dd>
          <dt>${B("Element feeding it", "Phần tử cấp vào")}</dt><dd>${esc(z.line)}</dd>
          <dt>${B("First bus", "Bus đầu vùng")}</dt><dd>${m.buses[z.start] ? esc(m.buses[z.start][0]) : ""}</dd>
          <dt>${B("Buses · load points", "Bus · điểm tải")}</dt><dd>${F.n(z.buses)} · ${F.n(q.loads.length)}</dd>
          <dt>${B("1 / 2 / 3-phase sections", "Đoạn 1 / 2 / 3 pha")}</dt><dd>${ph.join(" / ")}</dd>
          ${ug ? `<dt>${B("Underground sections", "Đoạn cáp ngầm")}</dt><dd>${F.n(ug)}</dd>` : ""}
          <dt>${B("Sw · Reg · Xfmr", "Dao · ĐA · MBA")}</dt><dd>${q.S} · ${q.R} · ${q.T}</dd>
          <dt>${B("Capacitors", "Tụ bù")}</dt><dd>${q.caps.map(x => `${esc(m.buses[x[0]][0])} (${F.n(x[1])} kvar)`).join(", ") || B("none", "không có")}</dd>${accRows(z.name)}</dl>
        ${top.length ? `<h4 class="zh">${B("Largest load points", "Điểm tải lớn nhất")}</h4><dl class="fsum zd">${top.map(l => `<dt>bus ${esc(m.buses[l[0]][0])}</dt><dd>${F.n1(l[1])} kW</dd>`).join("")}</dl>` : ""}`;
    }
    function feederHtml() {
      const all = FS().zoneStats(m, dt, null), ph = FS().phaseCounts(m, dt, null), ug = FS().ugCount(m, dt, null);
      return `<p class="big2">${esc(m.label)}</p><p>${B("The whole feeder, from the test-feeder model.", "Cả lưới, theo mô hình lưới mẫu.")} ${tag("data")}</p>
        <dl class="fsum zd"><dt>${B("Source bus", "Bus nguồn")}</dt><dd>${esc(m.root)}</dd>
          <dt>${B("Buses in the model · drawn", "Bus trong mô hình · được vẽ")}</dt><dd>${F.n(m.buses_in_model)} · ${F.n(m.buses_drawn)}</dd>
          <dt>${B("Buses with coordinates", "Bus có tọa độ")}</dt><dd>${F.pct(m.coord_share)}</dd>
          <dt>${B("1 / 2 / 3-phase sections", "Đoạn 1 / 2 / 3 pha")}</dt><dd>${ph.map(F.n).join(" / ")}</dd>
          <dt>${B("Underground sections", "Đoạn cáp ngầm")}</dt><dd>${F.n(ug)}</dd>
          <dt>${B("Sw · Reg · Xfmr", "Dao · ĐA · MBA")}</dt><dd>${all.S} · ${all.R} · ${all.T}</dd>
          <dt>${B("Capacitors · load points", "Tụ bù · điểm tải")}</dt><dd>${all.caps.length} · ${F.n(all.loads.length)}</dd>
          ${b.zones != null ? `<dt>${B("Zones · measuring devices", "Vùng · thiết bị đo")}</dt><dd>${b.zones} · ${b.devices}</dd>` : ""}
          ${b.placement ? `<dt>${B("Device placement", "Cách đặt thiết bị đo")}</dt><dd>${esc(b.placement)}</dd>` : ""}</dl>
        ${m.coord_share < 1 ? `<p class="sub">${B("Buses without coordinates in the data are drawn at their nearest upstream bus, so several buses can sit on one spot.", "Bus không có tọa độ trong dữ liệu được vẽ tại bus phía trên gần nhất, nên nhiều bus có thể chồng lên nhau.")}</p>` : ""}
        <h4 class="zh">${B("What is data and what is illustration", "Phần nào là dữ liệu, phần nào là minh họa")}</h4>
        <p class="sub">${B("Data: bus positions (rescaled, north up), lines and their phases, device kinds, load kW, zones, underground sections (line code ug_…). Derived by a fixed rule: one building per load point (kind from its kW band), pole kind from the phase count, riser poles and pad-mounted units where cables meet overhead lines. Illustration: pole spacing, cable pit covers, roads, districts, hills, trees, street lights, cars and birds.",
          "Dữ liệu: vị trí bus (đã quy đổi, bắc lên trên), đường dây và số pha, loại thiết bị, kW tải, vùng, đoạn cáp ngầm (mã dây ug_…). Suy ra bằng luật cố định: mỗi điểm tải một nhà (loại theo dải kW), loại cột theo số pha, cột chuyển nổi–ngầm và tủ đặt nền nơi cáp gặp dây trên không. Minh họa: khoảng cách cột, nắp hố cáp, đường, khu vực, đồi, cây, đèn đường, xe và chim.")}</p>`;
    }
    function modelHtml() {
      if (!b.events) return `<p class="sub">${B("No model evaluation for this feeder.", "Không có đánh giá mô hình cho lưới này.")}</p>`;
      const ra = rep && rep.accuracy_on_replay;
      return `<p class="big2">${F.pct(b.gbdt_acc)}</p><p>${B("GBDT names the right zone, all faults", "GBDT chỉ đúng vùng, mọi sự cố")} ${tag("mod")}</p>
        <dl class="fsum zd"><dt>${B("Simulated faults", "Sự cố mô phỏng")}</dt><dd>${F.n(b.events)}</dd>${b.fault_buses != null ? `<dt>${B("Fault buses", "Bus đặt sự cố")}</dt><dd>${F.n(b.fault_buses)}</dd>` : ""}
          <dt>${B("Load scenarios", "Kịch bản tải")}</dt><dd>${b.scenarios}</dd>
          <dt>${B("FPI · GBDT · GNN, all faults", "FPI · GBDT · GNN, mọi sự cố")}</dt><dd>${F.pct(b.fpi_acc)} · ${F.pct(b.gbdt_acc)} · ${F.pct(b.gnn_acc)}</dd>
          <dt>${B("400 Ω ground fault: FPI · GBDT · GNN", "Chạm đất 400 Ω: FPI · GBDT · GNN")}</dt><dd>${F.pct(b.fpi_slg400)} · ${F.pct(b.gbdt_slg400)} · ${F.pct(b.gnn_slg400)}</dd>
          <dt>${B("400 Ω ground-fault current vs head load current", "Dòng chạm đất 400 Ω so với dòng tải đầu tuyến")}</dt><dd>${F.pct(b.slg400_share)}</dd>
          <dt>${B("Chance (1 / zones)", "Đoán bừa (1 / số vùng)")}</dt><dd>${F.pct(b.chance)}</dd>
          ${ra ? `<dt>${B(`On the ${conv.length} replayed faults: FPI · GBDT · GNN`, `Trên ${conv.length} sự cố phát lại: FPI · GBDT · GNN`)}</dt><dd>${F.pct(ra.fpi)} · ${F.pct(ra.gbdt)} · ${F.pct(ra.gnn)}</dd>` : ""}</dl>
        ${ra ? `<p class="sub">${B("The replay set is small and drawn from the same sampled buses as the benchmark above; it is not a replacement for it.", "Tập phát lại nhỏ và lấy từ cùng các bus đã chọn như kết quả đánh giá ở trên; nó không thay thế kết quả đó.")}</p>` : ""}
        ${det && FE() ? FE().legend(EVC, { fpi: tr("FPI rule", "Quy tắc FPI"), gbdt: tr("GBDT (number on the right)", "GBDT (số bên phải)"), gnn: "GNN" })
          + `<h4 class="zh">${B("Right zone, by zone", "Đúng vùng, theo vùng")}</h4>${FE().bars(FE().rowsOf(det, "by_zone", m.zones.map(z => z.name)), EVC, { w: 300, lw: 60 })}`
          + `<h4 class="zh">${B("By fault type", "Theo loại sự cố")}</h4>${FE().bars(FE().rowsOf(det, "by_fault_type", ["SLG", "LL", "LLG", "3PH"].filter(k => ((det.gbdt || {}).by_fault_type || {})[k] != null)), EVC, { w: 300, lw: 60 })}`
          + `<h4 class="zh">${B("Ground faults by resistance (Ω)", "Chạm đất theo điện trở (Ω)")}</h4>${FE().lines(det, EVC, { w: 300 })}`
          + `<h4 class="zh">${B("One measuring device missing", "Thiếu một thiết bị đo")}</h4>${FE().bars(FE().rowsOf(det, "missing_sensor_accuracy", m.zones.map(z => z.name)), EVC, { w: 300, lw: 60 })}` : ""}
        <p class="sub">${B(`The models were trained on ${esc(trainLabel)} and applied here as they are. Every fault is an OpenDSS simulation; this is not a result on a real feeder.`,
          `Mô hình học trên ${esc(trainLabel)} và áp nguyên sang đây. Mọi sự cố là mô phỏng OpenDSS; đây không phải kết quả trên lưới thật.`)}</p>`;
    }
    function renderTab() {
      if (tab === "fault" && !(rep && inc())) tab = "zone";
      document.querySelectorAll("#tabs [data-tab]").forEach(x => x.setAttribute("aria-selected", String(x.dataset.tab === tab)));
      document.querySelectorAll("#rail [data-tab]").forEach(x => x.setAttribute("aria-current", String(x.dataset.tab === tab)));
      const box = $("tabbody"); box.innerHTML = tab === "fault" ? faultHtml() : tab === "zone" ? zoneHtml() : tab === "feeder" ? feederHtml() : tab === "read" ? readHtml() : modelHtml();
      const sh = box.querySelector('[data-act="sheet"]'); if (sh) sh.addEventListener("click", () => c.openSheet(zoneSheetHtml(selZone)));
      const rd = box.querySelector('[data-act="readings"]'); if (rd) rd.addEventListener("click", () => showReadings(selZone));
      box.querySelectorAll("[data-dev]").forEach(x => { const go = () => showReadings(x.dataset.dev); x.addEventListener("click", go); x.addEventListener("keydown", e => { if (e.key === "Enter") go(); }); });
      box.querySelectorAll("[data-znav]").forEach(x => x.addEventListener("click", () => { const n = m.zones.length, i = Math.max(0, zi(selZone)); selectZone(m.zones[(i + (+x.dataset.znav) + n) % n].name, false); }));
    }

    /* ---------- the readings sheet of one device in the replayed fault (lab.js openSheet: a native modal <dialog>) ---------- */
    function showReadings(d) {
      if (!(rep && inc() && inc().meas[d])) return;
      if (selZone !== d) { selZone = d; renderLeft(); if (api) api.setSelected(d); }
      c.openSheet(readingsHtml(d));
    }
    function readingsHtml(d) {
      const x = inc(), q = x.meas[d], t = TYPE[x.ftype] || [x.ftype, x.ftype], pf = rep.fpi_rule.phase_factor, gf = rep.fpi_rule.ground_factor;
      const pr = phaseRatio(d), gr = groundRatio(d), flag = devFlag(d), zr = rep.zones.find(z => z.zone === d), zm = m.zones[zi(d)];
      const PH = [["a", "Ia", "dIa", "Va", "Vapre", "dVa"], ["b", "Ib", "dIb", "Vb", "Vbpre", "dVb"], ["c", "Ic", "dIc", "Vc", "Vcpre", "dVc"]];
      const sgn = v => (v > 0 ? "+" : "") + F.d3(v), th = (en, v, k) => `<th class="r">${B(en, v)}${k ? `<br>${tag(k)}` : ""}</th>`;
      let h = `<header class="sh-h"><div><p class="crumb">${B(`${esc(m.label)} · ${esc(x.id)} · fault at bus ${esc(x.bus)} · ${t[0]} · ${fmtR(x.r_ohm)} Ω · load ${F.d3(x.load_mult)} × nominal`,
          `${esc(m.label)} · ${esc(x.id)} · sự cố tại bus ${esc(x.bus)} · ${t[1]} · ${fmtR(x.r_ohm)} Ω · tải ${F.d3(x.load_mult)} × định mức`)}</p>
        <h2 id="sheet-h">${B(`Readings at ${esc(d)}`, `Số đo tại ${esc(d)}`)}</h2>
        <p class="sub">${B("device on", "thiết bị trên")} ${esc(zr ? zr.line : "")}${zm ? ` · ${B("from the substation", "từ trạm")}: ${FS().zonePath(m, zm).map(esc).join(" › ")}` : ""}</p></div>
        <button type="button" class="sheet-x" aria-label="${esc(tr("Close", "Đóng"))}">×</button></header><div class="sh-b">`;
      if (rstep < 1) h += `<p class="note">${B("The replay is still before the fault: these are the values the device records once the fault starts.", "Phần phát lại vẫn ở trước sự cố: đây là các giá trị thiết bị ghi được khi sự cố bắt đầu.")}</p>`;
      h += `<section class="sh-sec sh-lead"><div class="big">${F.n(Imax(q))}<small>A</small></div>
        <p class="sub">${B("largest phase current during the fault", "dòng pha lớn nhất trong lúc sự cố")} ${tag("sim")}</p>
        <p>${flag ? B("Above a pickup: the fixed-threshold rule raises this device's flag.", "Vượt ngưỡng: luật ngưỡng cố định bật cờ ở thiết bị này.") : B("Below both pickups: no flag at this device.", "Dưới cả hai ngưỡng: thiết bị này không bật cờ.")} ${tag("rule")}</p></section>`;
      h += `<section class="sh-sec"><h3>${B("Current by phase", "Dòng điện theo pha")}</h3><div class="tw"><table class="sh-t"><thead><tr><th>${B("Phase", "Pha")}</th>
          ${th("During the fault (A)", "Trong sự cố (A)", "sim")}${th("Change |ΔI| (A)", "Thay đổi |ΔI| (A)", "der")}</tr></thead><tbody>`
        + PH.map(([p, I, dI]) => `<tr><td>${p}</td><td class="r">${F.n1(q[I])}</td><td class="r">${F.n1(q[dI])}</td></tr>`).join("")
        + `</tbody></table></div><dl class="fsum zd"><dt>${B("Residual current I₀ during the fault", "Dòng thứ tự không I₀ trong sự cố")} ${tag("sim")}</dt><dd>${F.n1(q.I0)} A</dd></dl>
        <p class="sub">${B("|ΔI| is the size of the change of the phase current phasor from before to during the fault.", "|ΔI| là độ lớn thay đổi của phasor dòng pha từ trước tới trong sự cố.")}</p></section>`;
      h += `<section class="sh-sec"><h3>${B("Voltage by phase", "Điện áp theo pha")}</h3><div class="tw"><table class="sh-t"><thead><tr><th>${B("Phase", "Pha")}</th>
          ${th("Before (pu)", "Trước (pu)", "sim")}${th("During the fault (pu)", "Trong sự cố (pu)", "sim")}${th("Change ΔV (pu)", "Thay đổi ΔV (pu)", "der")}</tr></thead><tbody>`
        + PH.map(([p, , , V, Vp, dV]) => `<tr><td>${p}</td><td class="r">${F.d3(q[Vp])}</td><td class="r">${F.d3(q[V])}</td><td class="r">${sgn(q[dV])}</td></tr>`).join("")
        + `</tbody></table></div></section>`;
      h += `<section class="sh-sec"><h3>${B("Fixed-threshold rule (FPI) in this fault", "Luật ngưỡng cố định (FPI) trong sự cố này")} ${tag("rule")}</h3>
        <dl class="fsum zd"><dt>${B("Phase ratio: largest phase current ÷ largest pre-fault phase current", "Tỉ số pha: dòng pha lớn nhất ÷ dòng pha lớn nhất trước sự cố")}</dt><dd>${pr != null ? `${F.d2(pr)} ${B("vs", "so với")} ${pf}` : "–"}</dd>
          <dt>${B("Ground ratio: 3|ΔI₀| ÷ the same pre-fault current", "Tỉ số đất: 3|ΔI₀| ÷ cùng dòng trước sự cố")}</dt><dd>${gr != null ? `${F.d2(gr)} ${B("vs", "so với")} ${gf}` : "–"}</dd>
          <dt>${B("Flag at this device", "Cờ ở thiết bị này")}</dt><dd>${flag ? B("raised", "bật") : B("not raised", "không bật")}</dd>
          <dt>${B("Devices flagged", "Các thiết bị bật cờ")}</dt><dd>${x.fpi_flagged.map(esc).join(", ") || B("none", "không có")}</dd>
          <dt>${B("Zone the rule blames", "Vùng luật chỉ ra")}</dt><dd>${x.fpi === "none" ? B("none", "không có") : esc(x.fpi)}</dd></dl>
        <p class="sub">${B("The ratios are recorded by the replay script from the same features the models read (scripts/multi_feeder_replay.py). The pre-fault current is floored at 5% of the feeder-head current so lightly loaded devices do not divide by almost zero.", "Các tỉ số do script phát lại ghi, từ cùng đặc trưng mà mô hình đọc (scripts/multi_feeder_replay.py). Dòng trước sự cố được chặn dưới ở 5% dòng đầu tuyến để thiết bị tải nhẹ không chia cho gần 0.")}</p></section>`;
      h += `<section class="sh-sec"><h3>${B("The models in this fault", "Mô hình trong sự cố này")} ${tag("mod")}</h3>` + (revealed()
        ? `<div class="tw"><table class="sh-t"><thead><tr><th>${B("Zone", "Vùng")}</th><th class="r">${B("GBDT score", "Điểm GBDT")}</th></tr></thead><tbody>${x.gbdt_top.map(z => `<tr><td>${zoneSpan(z[0])}</td><td class="r">${F.d2(z[1])}</td></tr>`).join("")}</tbody></table></div>
          <div class="tw"><table class="sh-t"><thead><tr><th>${B("Zone", "Vùng")}</th><th class="r">${B("GNN probability", "Xác suất GNN")}</th></tr></thead><tbody>${x.gnn_top.map(z => `<tr><td>${zoneSpan(z[0])}</td><td class="r">${F.d3(z[1])}</td></tr>`).join("")}</tbody></table></div>
          <dl class="fsum zd"><dt>${B("Zone that holds the fault", "Vùng có sự cố thật")}</dt><dd>${zoneSpan(x.zone)}</dd></dl>`
        : `<p class="sub">${B("Hidden until you pick a zone or the replay reaches the Model step.", "Ẩn tới khi bạn chọn vùng hoặc phần phát lại tới bước Mô hình.")}</p>`) + `</section>`;
      h += `<p class="sub">${B(`Simulated: OpenDSS power flow of the ${esc(m.label)} test feeder with measurement noise as in the study (results/feeders/replay.json, run record feeder_replay). Derived: computed from simulated values by a fixed formula. Rule: the fixed-threshold indicator. Model: trained on ${esc(trainLabel)}, not retrained here.`,
        `Mô phỏng: trào lưu OpenDSS của lưới mẫu ${esc(m.label)}, có nhiễu đo như trong nghiên cứu (results/feeders/replay.json, run record feeder_replay). Suy ra: tính từ số mô phỏng bằng công thức cố định. Luật: chỉ báo theo ngưỡng cố định. Mô hình: học trên ${esc(trainLabel)}, không học lại ở đây.`)}</p></div>`;
      return h;
    }

    /* ---------- bottom: step, play, stages, outage over time ---------- */
    const logX = (t, T) => 100 * Math.log1p(t) / Math.log1p(T);
    function renderStep() {
      if (!(rep && inc())) return;
      const x = inc(), p = pred(), pl = plan(), t = TYPE[x.ftype] || [x.ftype, x.ftype], head = rep.zones[0].zone, nd = rep.zones.length;
      $("step-t").innerHTML = B(`Step ${rstep + 1} of 6 · ${STAGES[rstep][0]}`, `Bước ${rstep + 1} / 6 · ${STAGES[rstep][1]}`);
      const notes = [
        B(`Normal supply from bus ${esc(m.root)} through ${nd} measuring devices, one per zone. Every lit building is a load point. Press Play.`, `Cấp điện bình thường từ bus ${esc(m.root)} qua ${nd} thiết bị đo, mỗi vùng một thiết bị. Mỗi tòa nhà sáng đèn là một điểm tải. Bấm Chạy.`),
        B(`A ${t[0]} fault through ${fmtR(x.r_ohm)} Ω at bus ${esc(x.bus)}. Recloser ${esc(head)} locks out and the feeder goes dark.`, `Sự cố ${t[1]} qua ${fmtR(x.r_ohm)} Ω tại bus ${esc(x.bus)}. Recloser ${esc(head)} khóa và cả tuyến mất điện.`),
        B(`Each device records currents and voltages before and during the fault. Zone colour: how much the current changed at its device.`, `Mỗi thiết bị ghi dòng và áp trước và trong lúc sự cố. Màu vùng: dòng thay đổi bao nhiêu ở thiết bị của vùng.`),
        B(`The fixed-threshold rule flags ${x.fpi_flagged.length} device${x.fpi_flagged.length === 1 ? "" : "s"} and blames ${x.fpi === "none" ? "no zone" : `zone ${esc(x.fpi)}`}.`, `Luật ngưỡng cố định bật cờ ${x.fpi_flagged.length} thiết bị và quy cho ${x.fpi === "none" ? "không vùng nào" : `vùng ${esc(x.fpi)}`}.`),
        B(`GBDT names zone ${esc(p)}, GNN names ${esc(x.gnn_top[0][0])}. ${p === x.zone ? "GBDT is right." : `The fault is in ${esc(x.zone)}: GBDT is wrong.`}`, `GBDT chọn vùng ${esc(p)}, GNN chọn ${esc(x.gnn_top[0][0])}. ${p === x.zone ? "GBDT đúng." : `Sự cố ở ${esc(x.zone)}: GBDT sai.`}`),
        B(`The study's plan for zone ${esc(p)}: open ${pl.opened.map(esc).join(", ")}${pl.steps.some(s => s.startsWith("Re-close")) ? `, re-close ${esc(head)}` : ""}${pl.closed_ties.length ? `, close ${pl.closed_ties.map(esc).join(", ")}` : ", no tie can close"}. ${F.n(pl.kw_dark_until_repair)} kW stays dark until repair.`,
          `Phương án của nghiên cứu cho vùng ${esc(p)}: mở ${pl.opened.map(esc).join(", ")}${pl.steps.some(s => s.startsWith("Re-close")) ? `, đóng lại ${esc(head)}` : ""}${pl.closed_ties.length ? `, đóng ${pl.closed_ties.map(esc).join(", ")}` : ", không dao liên lạc nào đóng được"}. ${F.n(pl.kw_dark_until_repair)} kW mất điện tới khi sửa.`),
      ];
      $("step-n").innerHTML = notes[rstep];
      $("stages").innerHTML = STAGES.map((s, i) => `<button type="button" role="tab" data-s="${i}" aria-selected="${i === rstep}" class="${i < rstep ? "done" : ""}"><span class="f"></span>${B(s[0], s[1])}</button>`).join("");
      $("stages").querySelectorAll("[data-s]").forEach(x2 => x2.addEventListener("click", () => go(+x2.dataset.s)));
      $("play").setAttribute("aria-pressed", String(playing)); $("play").setAttribute("aria-label", playing ? "Pause" : "Play");
      $("play-ic").setAttribute("d", playing ? "M3 2h3.5v12H3zM9.5 2H13v12H9.5z" : "M3 2v12l11-6z");
      const o = pl.outage;
      if (o) {
        const T = o.steps_automated[o.steps_automated.length - 1][0], Y = k => 46 - 42 * k / o.kw_total, s = o.steps_automated;
        const at = (steps, t2) => { let k = steps[0][1]; steps.forEach(([t0, kw]) => { if (t2 >= t0) k = kw; }); return k; };
        const bars = Array.from({ length: 64 }, (_, i) => { const t2 = Math.expm1((i + 0.5) / 64 * Math.log1p(T)), k = at(s, t2); return `<rect x="${(i * 100 / 64 + 0.15).toFixed(2)}" y="${Y(k).toFixed(2)}" width="${(100 / 64 - 0.5).toFixed(2)}" height="${(46 - Y(k)).toFixed(2)}" fill="var(--accent)" opacity=".55"/>`; }).join("");
        let path = ""; const cv = o.steps_conventional; for (let i = 0; i < cv.length - 1; i++) path += `${i ? "L" : "M"}${logX(cv[i][0], T)},${Y(cv[i][1])}H${logX(cv[i + 1][0], T)}`;
        $("hist").innerHTML = bars + `<path d="${path}V46" fill="none" stroke="var(--muted)" stroke-width="1" stroke-dasharray="3 2" vector-effect="non-scaling-stroke"/>`;
        $("axis").innerHTML = [0, rep.timing.automated_min, 10, rep.timing.manual_min, T].filter((v, i, a) => a.indexOf(v) === i).map((t2, i, a) => `<span style="left:${Math.min(97, Math.max(2, logX(t2, T)))}%">${t2}${i === a.length - 1 ? " min" : ""}</span>`).join("");
        const less = pl.kWmin_conventional ? 100 * (1 - pl.kWmin_automated / pl.kWmin_conventional) : null;
        $("hcap").innerHTML = B(`kW without power after the fault, plan for zone ${esc(p)}: bars automated, dashed manual (log time, assumed timing) · <b>${F.n(pl.kWmin_automated)}</b> vs <b>${F.n(pl.kWmin_conventional)}</b> kW·min${less != null ? `, ${less.toFixed(1)}% less` : ""}`,
          `kW mất điện sau sự cố, phương án cho vùng ${esc(p)}: cột là tự động, nét đứt là thủ công (thời gian log, giả định) · <b>${F.n(pl.kWmin_automated)}</b> so với <b>${F.n(pl.kWmin_conventional)}</b> kW·phút${less != null ? `, giảm ${less.toFixed(1)}%` : ""}`);
      }
    }
    const dwell = () => [3400, 4600, 5400, 5400, 5600, 6000][rstep];
    function setPlay(on) { playing = on; clearTimeout(playT); if (on) go(rstep === 5 ? 0 : rstep, true); else renderStep(); }
    function scheduleNext() {
      clearTimeout(playT);
      const ms = dwell(), f = document.querySelector(`#stages [data-s="${rstep}"] .f`);
      if (f && !reduce) { f.style.transition = "none"; f.style.width = "0"; void f.offsetWidth; f.style.transition = `width ${ms}ms linear`; f.style.width = "100%"; }
      playT = setTimeout(() => { if (rstep < 5) go(rstep + 1, true); else setPlay(false); }, ms);
    }
    function go(s, auto) {
      if (!auto && playing) { playing = false; clearTimeout(playT); }
      rstep = Math.max(0, Math.min(5, s)); layer = STAGES[rstep][2];
      if (rstep >= 1 && tab !== "fault" && auto) tab = "fault";
      renderAll();
      if (api && auto && rstep === 1) api.flyTo("alert");
      if (api && auto && rstep === 5) api.home();
      if (playing) scheduleNext();
    }
    function choose(i) {
      ri = Math.max(0, Math.min(conv.length - 1, i)); guess = null;
      $("inc-sel").value = String(ri);
      try { const u = new URL(location.href); u.searchParams.set("inc", conv[ri].id); history.replaceState(null, "", u); } catch (e) {}
      go(playing ? 0 : rstep);
    }

    /* ---------- labels and the floating card ---------- */
    const pinEls = {};
    function pinsSetup() {
      const box = $("pins"); box.innerHTML = ""; for (const k in pinEls) delete pinEls[k];
      m.zones.forEach(z => { const l = document.createElement("div"); l.className = "devl"; box.appendChild(l); pinEls[z.name] = l; });
      const s = document.createElement("div"); s.className = "pin"; box.appendChild(s); pinEls.src = s;
      const f = document.createElement("div"); f.className = "pin"; box.appendChild(f); pinEls.alert = f;
    }
    function pinsContent() {
      const x = rep ? inc() : null;
      m.zones.forEach(z => { const a = accOf(z.name), el = pinEls[z.name], q = x ? x.meas[z.name] : null;
        if (layer === "acc" && a != null) el.innerHTML = `${esc(z.name)}<b style="color:${FE().ramp(a)}">GBDT ${F.pct(a)}</b>`;
        else if (q && rstep >= 2 && layer === "current") el.innerHTML = `${esc(z.name)}<b>ΔI ${F.n(dImax(q))} A</b>`;
        else if (q && rstep >= 3 && layer === "fpi") el.innerHTML = `${esc(z.name)}<b>${devFlag(z.name) ? B("flag", "cờ") : "–"}</b>`;
        else if (q && rstep >= 4 && layer === "model") el.innerHTML = `${esc(z.name)}<b>${z.name === pred() ? B("GBDT pick", "GBDT chọn") : ""}${z.name === x.zone ? ` ${B("fault", "sự cố")}` : ""}</b>`;
        else el.innerHTML = `${esc(z.name)}<b>${F.n(z.kw)} kW</b>`; });
      pinsEls();
    }
    function pinsEls() {
      pinEls.src.innerHTML = `<span class="chip plain"><span class="ic">S</span><span>${B("Substation", "Trạm nguồn")}<small>${esc(m.root)} · ${b.head_kv_ll != null ? b.head_kv_ll : m.root_kv_ll} kV</small></span></span><div class="stem"></div>`;
      const x = rep ? inc() : null;
      pinEls.alert.innerHTML = x && rstep >= 1 ? `<span class="chip"><span class="ic" style="background:var(--red)">!</span><span>${B("Fault", "Sự cố")}<small>bus ${esc(x.bus)} · ${esc(x.ftype)} · ${fmtR(x.r_ohm)} Ω</small></span></span><div class="stem"></div>` : "";
    }
    function renderCard() {
      const card = $("card"), i = zi(popFor), z = m.zones[i]; if (!z) { card.hidden = true; return; }
      const q = FS().zoneStats(m, dt, i), x = rep ? inc() : null, r = x ? x.meas[z.name] : null;
      card.innerHTML = `<button type="button" class="x" aria-label="Close">×</button><div class="h"><div><h3>${B(`Zone ${esc(z.name)}`, `Vùng ${esc(z.name)}`)}</h3><p class="sub">${z.parent ? B(`fed from ${esc(z.parent)}`, `cấp từ ${esc(z.parent)}`) : B("fed from the substation", "cấp từ trạm")} · ${z.kv_ll} kV</p></div></div>`
        + (r && rstep >= 1
          ? `<div class="big">${F.n(dImax(r))}<small>A</small></div><p class="sub">${B(`largest change in phase current at device ${esc(z.name)} in this fault`, `thay đổi dòng pha lớn nhất tại thiết bị ${esc(z.name)} trong sự cố này`)}</p>
            <div class="srcl">${tag("sim")}<span>${rstep >= 3 ? (devFlag(z.name) ? B("FPI flag raised", "FPI bật cờ") : B("no FPI flag", "FPI không bật cờ")) : B("state", "trạng thái") + " " + repStateTxt(z.name)}</span></div>`
          : `<div class="big">${F.n(z.kw)}<small>kW</small></div><p class="sub">${B(`load in the zone, ${F.n(q.loads.length)} load points`, `tải trong vùng, ${F.n(q.loads.length)} điểm tải`)}</p>
            <div class="srcl">${tag("data")}<span>${B("Sw · Reg · Xfmr", "Dao · ĐA · MBA")} ${q.S} · ${q.R} · ${q.T}</span></div>`)
        + `<div class="acts"><button type="button" class="abtn p" data-act="fly">${B("Fly to", "Bay tới")}</button>${r ? `<button type="button" class="abtn" data-act="readings">${B("See readings", "Xem số đo")}</button>` : ""}<button type="button" class="abtn" data-act="details">${B("Zone details", "Chi tiết vùng")}</button></div>`;
      card.hidden = false;
      card.querySelector(".x").addEventListener("click", () => { popFor = null; card.hidden = true; });
      card.querySelector('[data-act="fly"]').addEventListener("click", () => api && api.flyTo(popFor));
      const rd = card.querySelector('[data-act="readings"]'); if (rd) rd.addEventListener("click", () => showReadings(popFor));
      card.querySelector('[data-act="details"]').addEventListener("click", () => showDetails());
    }
    const ZST = { live: ["energized", "có điện"], dark: ["dark", "mất điện"], iso: ["isolated", "cô lập"], tie: ["fed through a tie", "cấp qua dao liên lạc"] };
    const repStateTxt = z => B(...ZST[repState(z)]);
    /* the zone sheet (lab.js openSheet: a native modal <dialog>): everything the data says about one zone */
    function zoneSheetHtml(name) {
      const i = zi(name), z = m.zones[i]; if (!z) return "";
      const q = FS().zoneStats(m, dt, i), ph = FS().phaseCounts(m, dt, i), ug = FS().ugCount(m, dt, i), kids = FS().childZones(m, z);
      const KIND = { S: ["Switch", "Dao"], R: ["Regulator", "Điều áp"], T: ["Transformer", "Máy biến áp"] }, ek = dt.edge_kind || "", ugs = new Set(dt.ug_edges || []);
      const devs = m.edges.map((e, k) => [e, k]).filter(([e, k]) => e[2] === i && KIND[ek[k]]);
      const bn = x => m.buses[x] ? esc(m.buses[x][0]) : "";
      const loads = FS().topLoads(q.loads, q.loads.length);
      let h = `<header class="sh-h"><div><p class="crumb">${B(`${esc(m.label)} · ${z.kv_ll} kV · OpenDSS model`, `${esc(m.label)} · ${z.kv_ll} kV · mô hình OpenDSS`)}</p>
        <h2 id="sheet-h">${B(`Zone ${esc(z.name)}`, `Vùng ${esc(z.name)}`)}</h2><p class="sub">${B("from the substation", "từ trạm")}: ${FS().zonePath(m, z).map(esc).join(" › ")}</p></div>
        <button type="button" class="sheet-x" aria-label="${esc(tr("Close", "Đóng"))}">×</button></header><div class="sh-b">
        <section class="sh-sec sh-lead"><div class="big">${F.n(z.kw)}<small>kW</small></div><p class="sub">${B(`load in the zone, over ${F.n(q.loads.length)} load points`, `tải trong vùng, trên ${F.n(q.loads.length)} điểm tải`)} ${tag("data")}</p></section>
        <section class="sh-sec"><h3>${B("The zone in the feeder", "Vùng trong lưới")} ${tag("data")}</h3><dl class="fsum zd">
          <dt>${B("Child zones", "Vùng con")}</dt><dd>${kids.map(esc).join(", ") || B("none", "không có")}</dd>
          <dt>${B("Element feeding it", "Phần tử cấp vào")}</dt><dd>${esc(z.line)}</dd>
          <dt>${B("First bus", "Bus đầu vùng")}</dt><dd>${bn(z.start)}</dd>
          <dt>${B("Voltage", "Điện áp")}</dt><dd>${z.kv_ll} kV</dd>
          <dt>${B("Buses · load points", "Bus · điểm tải")}</dt><dd>${F.n(z.buses)} · ${F.n(q.loads.length)}</dd>
          <dt>${B("1 / 2 / 3-phase sections", "Đoạn 1 / 2 / 3 pha")}</dt><dd>${ph.map(F.n).join(" / ")}</dd>
          <dt>${B("Underground sections", "Đoạn cáp ngầm")}</dt><dd>${F.n(ug)}</dd>
          <dt>${B("Sw · Reg · Xfmr", "Dao · ĐA · MBA")}</dt><dd>${q.S} · ${q.R} · ${q.T}</dd></dl></section>`;
      if (det) h += `<section class="sh-sec"><h3>${B("How the methods do in this zone", "Các cách định vị làm thế nào ở vùng này")} ${tag("mod")}</h3><dl class="fsum zd">${accRows(z.name)}</dl></section>`;
      h += `<section class="sh-sec"><h3>${B(`Devices (${devs.length})`, `Thiết bị (${devs.length})`)} ${tag("data")}</h3>` + (devs.length
        ? `<div class="tw"><table class="sh-t"><thead><tr><th>${B("Kind", "Loại")}</th><th>${B("From bus", "Từ bus")}</th><th>${B("To bus", "Tới bus")}</th><th class="r">${B("Phases", "Số pha")}</th></tr></thead><tbody>`
          + devs.map(([e, k]) => `<tr><td>${B(...KIND[ek[k]])}</td><td class="mono">${bn(e[0])}</td><td class="mono">${bn(e[1])}</td><td class="r">${(dt.edge_phases || [])[k] || ""}</td></tr>`).join("") + `</tbody></table></div>`
        : `<p class="sub">${B("No switch, regulator or transformer in this zone.", "Vùng này không có dao, điều áp hay máy biến áp.")}</p>`) + `</section>`;
      h += `<section class="sh-sec"><h3>${B(`Capacitors (${q.caps.length})`, `Tụ bù (${q.caps.length})`)} ${tag("data")}</h3>` + (q.caps.length
        ? `<div class="tw"><table class="sh-t"><thead><tr><th>Bus</th><th class="r">kvar</th></tr></thead><tbody>${q.caps.map(x => `<tr><td class="mono">${bn(x[0])}</td><td class="r">${F.n(x[1])}</td></tr>`).join("")}</tbody></table></div>`
        : `<p class="sub">${B("None in this zone.", "Vùng này không có.")}</p>`) + `</section>`;
      h += `<section class="sh-sec"><h3>${B(`Load points (${F.n(loads.length)}), largest first`, `Điểm tải (${F.n(loads.length)}), lớn trước`)} ${tag("data")}</h3>` + (loads.length
        ? `<div class="tw tall"><table class="sh-t"><thead><tr><th>Bus</th><th class="r">kW</th></tr></thead><tbody>${loads.map(l => `<tr><td class="mono">${bn(l[0])}</td><td class="r">${F.n1(l[1])}</td></tr>`).join("")}</tbody></table></div>`
        : `<p class="sub">${B("No load in this zone.", "Vùng này không có tải.")}</p>`) + `</section>`;
      if (ug) h += `<section class="sh-sec"><h3>${B(`Underground sections (${ug})`, `Đoạn cáp ngầm (${ug})`)} ${tag("data")}</h3><div class="tw"><table class="sh-t"><thead><tr><th>${B("From bus", "Từ bus")}</th><th>${B("To bus", "Tới bus")}</th><th class="r">${B("Phases", "Số pha")}</th></tr></thead><tbody>`
        + m.edges.map((e, k) => [e, k]).filter(([e, k]) => e[2] === i && ugs.has(k)).map(([e, k]) => `<tr><td class="mono">${bn(e[0])}</td><td class="mono">${bn(e[1])}</td><td class="r">${(dt.edge_phases || [])[k] || ""}</td></tr>`).join("") + `</tbody></table></div></section>`;
      h += `<p class="sub">${B("Data: from the OpenDSS test-feeder model (feeder_maps.json, feeder_details.json). Underground means the line code starts with ug_ or ug-. Counts per zone: feeder_stats.js, the same code the Monitor uses.",
        "Dữ liệu: từ mô hình lưới mẫu OpenDSS (feeder_maps.json, feeder_details.json). Cáp ngầm là đoạn có mã dây bắt đầu bằng ug_ hoặc ug-. Phép đếm theo vùng: feeder_stats.js, cùng code với trang Giám sát.")}</p></div>`;
      return h;
    }
    const showDetails = () => { if (popFor || selZone) c.openSheet(zoneSheetHtml(popFor || selZone)); };
    function onFrame(a) {
      const put = (el, key) => { if (!el) return; const [x, y, vis] = a.project(key); el.style.display = vis ? "" : "none"; if (vis) { el.style.left = x + "px"; el.style.top = y + "px"; } };
      m.zones.forEach(z => put(pinEls[z.name], z.name)); put(pinEls.src, "src");
      if (pinEls.alert) { if (rep && inc() && rstep >= 1) put(pinEls.alert, "alert"); else pinEls.alert.style.display = "none"; }
      const card = $("card");
      if (popFor && !card.hidden) {
        const [x, y, vis] = a.project(popFor), world = $("world"), W = world.clientWidth, H = world.clientHeight, w = card.offsetWidth;
        const bar = document.querySelector("header.bar"), wTop = world.getBoundingClientRect().top;
        const safe = Math.max(8, (bar ? bar.getBoundingClientRect().bottom - wTop : 0) + 8), top0 = W < 1000 ? safe : Math.max(70, safe), bottom0 = W < 1000 ? 8 : 24;
        card.style.maxHeight = Math.max(160, H - top0 - bottom0) + "px";
        const h = card.offsetHeight;
        let L = x + 40, Tp = y - h - 20; if (L + w > W - 370) L = x - w - 40; L = Math.max(360, Math.min(L, W - w - 370));
        if (W < 1000) { L = Math.max(8, Math.min(x - w / 2, W - w - 8)); Tp = y - h - 30; }
        Tp = Math.max(top0, Math.min(Tp, H - h - bottom0));
        card.style.left = L + "px"; card.style.top = Tp + "px"; card.style.visibility = vis ? "" : "hidden";
      }
    }

    /* ---------- selection and the scene ---------- */
    function selectZone(name, open) {
      selZone = name; if (api) { api.setSelected(name); api.flyTo(name); }
      if (open) { popFor = name; renderCard(); }
      renderLeft(); if (tab === "zone") renderTab();
    }
    /* zone colour per layer; during a replay the zone state (dark, isolated, back) always drives the lit windows */
    function tintFor() {
      const x = rep ? inc() : null;
      if (layer === "acc" && det && FE()) return z => accOf(z) != null ? FE().ramp(accOf(z)) : null;
      if (!x || rstep < 2) return null;
      if (layer === "current") { const mx = Math.max(1, ...rep.zones.map(z => dImax(x.meas[z.zone]))); return z => x.meas[z] ? hexMix("#5a5f66", "#ff6a5a", Math.min(1, dImax(x.meas[z]) / mx)) : null; }
      if (layer === "fpi" && rstep >= 3) return z => devFlag(z) ? "#e7b04f" : "#5a5f66";
      if (layer === "model" && rstep >= 4) return z => z === pred() ? "#8fb3ee" : z === x.zone ? "#5cc28a" : "#5a5f66";
      return null;
    }
    const paint = () => {
      if (api) {
        const x = rep ? inc() : null, tint = tintFor();
        api.setZones(x ? repState : null, tint || layer === "current" || layer === "fpi" || layer === "model" ? "state" : layer === "acc" ? "state" : layer, tint);
        api.setAlert(x && rstep >= 1 ? String(x.bus) : null);
        api.setSelected(selZone);
      }
      pinsContent();
    };
    async function setScene(style) {
      root.dataset.scene = style; renderTitle();
      if (building) await building;
      if (api) { api.dispose(); api = null; }
      $("loading").style.display = "";
      building = window.Feeder3D.create($("world"), { feeder: m, details: dt, theme: style, reduceMotion: reduce, onFrame,
        onPick: key => { if (key === "alert") setTab("fault"); else if (key && zi(key) >= 0) selectZone(key, true); } })
        .then(a => { api = a; $("loading").style.display = "none"; paint(); })
        .catch(e => { console.warn("lab: 3D scene failed", e); $("loading").innerHTML = B("The 3D view could not start (WebGL or the model files did not load).", "Không mở được cảnh 3D (WebGL hoặc file mô hình không tải được)."); });
      await building; building = null;
    }
    function renderFoot() {
      $("foot-p").innerHTML = B(`A simulation study by an electrical engineering student (Chau Nguyen). Drawing data: <code>docs/study/feeder_maps.json</code> and <code>feeder_details.json</code> (scripts/export_feeder_maps.py, scripts/export_feeder_details.py); model results: <code>docs/study/data.js</code> (scripts/build_study_site.py); fault replay: <code>docs/study/replay.json</code> (scripts/multi_feeder_replay.py, outage over time added by scripts/build_study_site.py); all built from <code>results/</code>. Parts: Autodesk Fusion (<code>mech/fusion/world_assets.py</code>), devices and substation: SolidWorks. The test feeders have no real location, so the town, roads, hills, trees, street lights, cars and birds are illustration.`,
        `Nghiên cứu mô phỏng của một sinh viên kỹ thuật điện (Chau Nguyen). Dữ liệu vẽ: <code>docs/study/feeder_maps.json</code> và <code>feeder_details.json</code> (scripts/export_feeder_maps.py, scripts/export_feeder_details.py); kết quả mô hình: <code>docs/study/data.js</code> (scripts/build_study_site.py); phát lại sự cố: <code>docs/study/replay.json</code> (scripts/multi_feeder_replay.py, kW mất điện theo thời gian do scripts/build_study_site.py thêm vào); tất cả dựng từ <code>results/</code>. Chi tiết 3D: Autodesk Fusion (<code>mech/fusion/world_assets.py</code>), thiết bị và trạm: SolidWorks. Các lưới mẫu không có vị trí thật, nên thị trấn, đường, đồi, cây, đèn đường, xe và chim là minh họa.`);
    }
    function renderAll() { renderTitle(); renderLayers(); renderLeft(); renderModel(); renderTab(); renderStep(); pinsContent(); if (popFor) renderCard(); renderFoot(); paint(); }

    /* ---------- the fault picker (shown only when this feeder has a replay) ---------- */
    function setupReplay() {
      conv = rep.incidents.filter(x => x.converged);
      if (!conv.length) { rep = null; return; }
      root.dataset.rep = "1";
      const sel = $("inc-sel");
      const fill = () => { sel.innerHTML = conv.map((x, i) => `<option value="${i}">${esc(x.id)} · bus ${esc(x.bus)} · ${esc(x.ftype)} · ${fmtR(x.r_ohm)} Ω</option>`).join(""); sel.value = String(ri); };
      const wi = conv.findIndex(x => x.id === new URLSearchParams(location.search).get("inc")); if (wi >= 0) ri = wi;
      fill(); rerender.push(fill);
      sel.addEventListener("change", e => choose(+e.target.value));
      const hifR = S.config && S.config.hif_arc_min_r;
      const filters = { "pick-rand": () => true, "pick-miss": x => x.gbdt_top[0][0] !== x.zone, "pick-hif": x => x.ftype === "SLG" && hifR != null && x.r_ohm >= hifR };
      Object.entries(filters).forEach(([id, f]) => {
        const btn = $(id), pool = () => conv.map((x, i) => [x, i]).filter(([x]) => f(x)).map(([, i]) => i).filter(i => i !== ri);
        btn.disabled = !conv.some(x => f(x)); btn.title = btn.disabled ? tr("No such fault among the replayed faults of this feeder", "Không có sự cố như vậy trong các sự cố phát lại của lưới này") : "";
        btn.addEventListener("click", () => { const p = pool(); if (p.length) choose(p[Math.floor(Math.random() * p.length)]); });
      });
      $("play").addEventListener("click", () => setPlay(!playing));
      tab = "fault";
    }

    /* ---------- start ---------- */
    c.setSceneHook(setScene);
    Promise.all([fetch("../study/feeder_maps.json").then(r => r.json()), fetch("../study/feeder_details.json").then(r => r.json()),
      fetch("../study/replay.json?v=20261129d").then(r => r.ok ? r.json() : null).catch(e => { console.warn("lab: replay.json did not load", e); return null; }),
      window.Feeder3D ? null : loadJs(ENGINE)])
      .then(([maps, dets, reps]) => {
        m = maps.feeders[FEED]; dt = (dets.feeders || {})[FEED] || {};
        if (!m) { $("tabbody").innerHTML = B(`No drawing data for feeder "${esc(FEED)}".`, `Không có dữ liệu vẽ cho lưới "${esc(FEED)}".`); return; }
        rep = reps && reps.feeders && reps.feeders[FEED] && reps.feeders[FEED].status === "replayed" ? reps.feeders[FEED] : null;
        if (rep) setupReplay();
        barH(); $("world").append($("pins"), $("card"));
        selZone = m.zones.length ? m.zones[0].name : null;
        renderRail(); pinsSetup();
        $("z-in").addEventListener("click", () => api && api.zoom(0.7)); $("z-out").addEventListener("click", () => api && api.zoom(1.4));
        $("z-home").addEventListener("click", () => api && api.home()); $("z-top").addEventListener("click", () => api && api.topDown());
        document.querySelectorAll("#scene-seg [data-scene]").forEach(x => x.addEventListener("click", () => { store.set("shf-lab-scene", x.dataset.scene); setScene(x.dataset.scene); }));
        document.addEventListener("keydown", e => { if (e.key === "Escape" && popFor && !c.sheetOpen()) { popFor = null; $("card").hidden = true; } });
        rerender.push(renderAll);
        setLang(root.lang, false); themeLabel();
        setScene(root.dataset.scene || "night");
      })
      .catch(e => { console.warn("lab: feeder data did not load", e); $("tabbody").innerHTML = B("The feeder data could not be loaded. Open this page through a web server.", "Không tải được dữ liệu lưới. Hãy mở trang qua web server."); });
  }
  window.LabFeeders = { start };
})();
