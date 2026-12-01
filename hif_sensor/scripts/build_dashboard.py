"""Build the Tier-1 Edge HIF Sensor page (index.html + figures/ + data/).

The page uses the research-page look shared with docs/summary/ (Source Serif 4 headings, Source Sans 3
text, warm paper, one blue accent, figures with captions, charts before tables). Every number on the page
is read at build time from results/ and circuit/ltspice_results.json; none is typed into the HTML, and
nothing is recomputed here that a result file already records. EN/VI (shf-lang) and theme (shf-theme)
keys are shared with the other pages of the site.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "results"
esc = html.escape


def T(en: str, vi: str) -> str:
    return f'<span data-l="en">{en}</span><span data-l="vi">{vi}</span>'


def pct(v, digits=1) -> str:
    if v is None:
        return "—"
    return f"{float(v) * 100:.{digits}f}%"


def num(v, spec: str) -> str:
    return "—" if v is None else format(v, spec)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def copy_assets(out_dir: Path):
    fig_dir = out_dir / "figures"
    data_dir = out_dir / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    fig_src = RESULTS / "figures"
    copied_figs = []
    if fig_src.exists():
        for p in sorted(fig_src.glob("*.png")):
            shutil.copy2(p, fig_dir / p.name)
            copied_figs.append(p.name)

    data_files = [
        (ROOT / "circuit" / "ltspice_results.json", "ltspice_results.json"),
        (RESULTS / "metrics.json", "metrics.json"),
        (RESULTS / "real_vehif.json", "real_vehif.json"),
        (RESULTS / "real_vehif_tests.csv", "real_vehif_tests.csv"),
        (RESULTS / "test_vectors.json", "test_vectors.json"),
        (RESULTS / "test_vectors_phase15.json", "test_vectors_phase15.json"),
        (RESULTS / "c_firmware_verify.json", "c_firmware_verify.json"),
        (RESULTS / "phase15_vehif.json", "phase15_vehif.json"),
        (RESULTS / "provenance" / "manifest.json", "provenance_manifest.json"),
        (ROOT / "firmware" / "hif_model.h", "hif_model.h"),
        (ROOT / "firmware" / "hif_model_phase15.h", "hif_model_phase15.h"),
    ]
    copied_data = []
    for src, dst_name in data_files:
        if src.exists():
            shutil.copy2(src, data_dir / dst_name)
            copied_data.append((dst_name, src.stat().st_size))
    return copied_figs, copied_data


def vi_split(txt: str) -> str:
    """Vietnamese for the Phase 1.5 split protocol string; the numbers are those of the file. English if it changes."""
    m = re.fullmatch(r"(\d+)% held-out real test / (\d+)% adaptation pool, recording-ID disjoint, stratified by peak current, (\d+) seeds", txt or "")
    if not m:
        return txt
    return (f"{m.group(1)}% bản ghi thật để kiểm tra, {m.group(2)}% để tinh chỉnh, không chung bản ghi, "
            f"chia đều theo dòng đỉnh, {m.group(3)} lần chia")


def vi_part(txt: str) -> str:
    """Vietnamese for the CT and filter names read from ltspice_results.json."""
    out = txt or ""
    for en, vi in (("clamp CT", "biến dòng kẹp"), ("4th-order Butterworth low-pass", "thông thấp Butterworth bậc 4")):
        out = out.replace(en, vi)
    return out


def howread(items: list[tuple[str, str]], title: tuple[str, str] = ("How to read the chart", "Cách đọc biểu đồ")) -> str:
    """'How to read' box under a figure (AGENTS.md rule 9). Words only: the numbers are in the figure."""
    lis = "".join(f"<li>{T(e, v)}</li>" for e, v in items)
    return f'<div class="howread"><p class="hr-h">{T(*title)}</p><ul>{lis}</ul></div>'


# 'How to read' text for each result PNG (AGENTS.md rule 9); words only, the numbers are in the figures
PNG_HOWREAD = {'example_waveforms.png': [('Each strip is one simulated event: current against time in milliseconds, with a red line where the event starts.', 'Mỗi dải là một sự kiện mô phỏng: dòng điện theo thời gian (mili giây), vạch đỏ là lúc sự kiện bắt đầu.'), ('The top strips are arcing faults on different ground surfaces; the rest are normal events (load step, capacitor switching, inrush, motor start, arc welder, nonlinear load) the detector must not alarm on.', 'Các dải trên cùng là sự cố hồ quang trên các mặt đất khác nhau; các dải còn lại là sự kiện bình thường (tải đổi bậc, đóng tụ, dòng xung kích, khởi động động cơ, máy hàn, tải phi tuyến) mà bộ phát hiện không được báo động.')], 'detection_by_surface.png': [('One group per ground surface. Bar height is the share of simulated arcing faults detected, with the threshold set for few false alarms.', 'Mỗi nhóm là một loại mặt đất. Chiều cao thanh là tỉ lệ sự cố hồ quang mô phỏng được phát hiện, với ngưỡng đặt để ít báo nhầm.'), ('Blue is the int8 network. The relay and the third-harmonic level are the other two colours; their bars are so short they barely show.', 'Xanh là mạng int8. Rơ-le và mức hài bậc 3 là hai màu còn lại; thanh của chúng ngắn tới mức gần như không thấy.')], 'leave_one_surface_out.png': [('Each bar is detection on one ground surface when the network was trained without that surface. Bars near the top mean it still works on a surface it never saw.', 'Mỗi thanh là tỉ lệ phát hiện trên một loại mặt đất khi mạng học mà không có mặt đất đó. Thanh gần đỉnh nghĩa là mạng vẫn chạy được trên mặt đất chưa từng thấy.')], 'detection_vs_current.png': [('Across: bands of simulated arc current (A rms). Up: share of those faults detected. n inside each bar is how many faults fall in the band.', 'Trục ngang: các dải dòng hồ quang mô phỏng (A rms). Trục đứng: tỉ lệ sự cố được phát hiện. n trong mỗi thanh là số sự cố trong dải đó.')], 'false_alarm_by_disturbance.png': [('Each bar is the share of normal events of one kind that raised an alarm, on the test set. Lower is better; a missing bar means no alarm at all.', 'Mỗi thanh là tỉ lệ sự kiện bình thường của một loại mà vẫn báo động, trên tập kiểm tra. Càng thấp càng tốt; không có thanh nghĩa là không báo động lần nào.')], 'real_detection_by_current.png': [('One pair per band of fault current: blue the simulated arcs, orange the real VeHIF recordings; n is how many real recordings fall in the band.', 'Mỗi cặp là một dải dòng sự cố: xanh là hồ quang mô phỏng, cam là bản ghi thật VeHIF; n là số bản ghi thật trong dải.'), ('Where the orange bar is far below the blue one, the simulator and the real faults differ most: at the smallest currents.', 'Chỗ thanh cam thấp hơn hẳn thanh xanh là chỗ mô phỏng và sự cố thật khác nhau nhiều nhất: ở dòng nhỏ nhất.')], 'real_vs_sim_waveform.png': [('Three cycles of fault current: left a real 22 kV vegetation fault, right a simulated dry-grass arc.', 'Ba chu kỳ dòng sự cố: bên trái là sự cố chạm cây 22 kV thật, bên phải là hồ quang cỏ khô mô phỏng.'), ('The real current is smooth and symmetric; the simulated one stalls flat near zero and changes from one half-cycle to the next. That difference is why detection drops on real faults.', 'Dòng thật trơn và đối xứng; dòng mô phỏng dừng phẳng gần không và đổi từ nửa chu kỳ này sang nửa chu kỳ khác. Khác biệt đó là lý do tỉ lệ phát hiện giảm trên sự cố thật.')], 'real_current_at_first_alarm.png': [("Across: the real fault current (A rms over the detector's window) when the first alarm was raised. Up: how many recordings.", 'Trục ngang: dòng sự cố thật (A rms trong cửa sổ của bộ phát hiện) lúc báo động đầu tiên. Trục đứng: số bản ghi.'), ('Tall bars on the left mean most faults the detector caught carried very small currents, far below what a relay sees.', 'Các cột cao bên trái nghĩa là phần lớn sự cố bộ phát hiện bắt được có dòng rất nhỏ, thấp xa so với mức rơ-le thấy được.')], 'phase15_adaptation.png': [('Left: across, the share of the adaptation recordings used; up, detection on real recordings held out for testing. Green fine-tunes the whole network, blue only its last layer; solid lines are all recordings, dashed the small-current ones; whiskers show the spread over splits.', 'Bên trái: trục ngang là phần bản ghi dùng để tinh chỉnh; trục đứng là tỉ lệ phát hiện trên bản ghi thật để riêng. Xanh lá là tinh chỉnh cả mạng, xanh dương chỉ tinh chỉnh lớp cuối; nét liền là mọi bản ghi, nét đứt là bản ghi dòng nhỏ; râu cho thấy độ trải qua các lần chia.'), ('Right: the same held-out recordings by current band, grey before adaptation and green after.', 'Bên phải: cùng phần bản ghi để riêng, chia theo dải dòng, xám là trước tinh chỉnh và xanh lá là sau.')], 'phase15_ablation.png': [('Each group keeps one set of input features (named under the group, with the count in brackets). Blue is detection on simulated arcs, orange on real recordings, red the false alarms on simulated normal events.', 'Mỗi nhóm giữ một bộ đặc trưng đầu vào (tên dưới nhóm, số đặc trưng trong ngoặc). Xanh là phát hiện trên hồ quang mô phỏng, cam là trên bản ghi thật, đỏ là báo nhầm trên sự kiện bình thường mô phỏng.'), ('Where the orange bar falls most, the features left out are the ones real faults need.', 'Nhóm nào thanh cam tụt nhiều nhất thì các đặc trưng bị bỏ ra chính là thứ sự cố thật cần.')], 'front_end_bode.png': [('Top: gain of the input filter against frequency on a log scale. The vertical lines mark the −3 dB corner and the Nyquist frequency of the ADC. Solid is LTspice, dashed the Python model; when they overlap, the two agree.', 'Trên: độ lợi của bộ lọc đầu vào theo tần số, thang log. Hai vạch đứng là tần số cắt −3 dB và tần số Nyquist của ADC. Nét liền là LTspice, nét đứt là mô hình Python; trùng nhau nghĩa là hai bên khớp.'), ('Bottom: the phase shift the filter adds at each frequency.', 'Dưới: độ lệch pha mà bộ lọc thêm vào ở từng tần số.')], 'phase15_50hz_vs_60hz.png': [('Left: filter gain against frequency for the current board and for the board with two resistors scaled for 50 Hz. The dotted lines mark the Nyquist frequency on a 50 Hz and a 60 Hz grid; the lower a curve sits at its line, the more aliasing it blocks.', 'Bên trái: độ lợi bộ lọc theo tần số của mạch hiện tại và của mạch đã đổi hai điện trở cho 50 Hz. Hai vạch chấm là tần số Nyquist ở lưới 50 Hz và 60 Hz; đường cong càng thấp tại vạch của nó thì càng chặn được nhiều nhiễu răng cưa.'), ('Right: detection on the real recordings by current band, resampled to 60 Hz (blue) and at their native 50 Hz (orange). Bars of equal height mean the grid frequency does not change the result.', 'Bên phải: tỉ lệ phát hiện trên bản ghi thật theo dải dòng, khi lấy mẫu lại về 60 Hz (xanh) và ở 50 Hz gốc (cam). Hai thanh cao bằng nhau nghĩa là tần số lưới không làm đổi kết quả.')]}


def figure_img(fig_dir: Path, fname: str, cap_en: str, cap_vi: str, n: str = "") -> str:
    """A result figure (PNG) with its caption; empty when the PNG was not produced."""
    if not (fig_dir / fname).exists():
        return ""
    lab = f"<b>{T('Figure ' + n + '.', 'Hình ' + n + '.')}</b> " if n else ""
    hr = howread(PNG_HOWREAD[fname], ("How to read the figure", "Cách đọc hình")) if fname in PNG_HOWREAD else ""
    return (f'<figure class="pfig"><img src="figures/{esc(fname)}" alt="{esc(cap_en)}" loading="lazy">'
            f'<figcaption>{lab}{T(esc(cap_en), esc(cap_vi))}</figcaption>{hr}</figure>')


def _width(v, vmax) -> float:
    return max(1.0, min(100.0, 100.0 * float(v) / vmax)) if vmax else 0.0


def bars(rows, vmax=1.0, fmt=pct) -> str:
    """Horizontal bars: rows of (label_html, value, css class)."""
    out = []
    for label, v, cls in rows:
        w, txt = (0.0, "—") if v is None else (_width(v, vmax), fmt(v))
        c = f" {cls}" if cls else ""
        out.append(f'<div class="brow"><span class="blab">{label}</span><span class="btrack">'
                   f'<span class="bfill{c}" style="width:{w:.1f}%"></span></span><span class="bval">{txt}</span></div>')
    return '<div class="bars">' + "".join(out) + "</div>"


def grouped(groups, series, vmax=1.0, fmt=pct) -> str:
    """Grouped bars: groups of (label_html, [value per series]); series of (css class, legend html)."""
    legend = '<div class="legend">' + "".join(f'<span><i class="{c}"></i>{lab}</span>' for c, lab in series) + "</div>"
    rows = []
    for label, vals in groups:
        lines = []
        for (cls, _), v in zip(series, vals):
            w, txt = (0.0, "—") if v is None else (_width(v, vmax), fmt(v))
            lines.append(f'<span class="gline"><span class="btrack"><span class="bfill {cls}" style="width:{w:.1f}%">'
                         f'</span></span><span class="bval">{txt}</span></span>')
        rows.append(f'<div class="grow"><span class="blab">{label}</span><span class="glines">{"".join(lines)}</span></div>')
    return legend + '<div class="gbars">' + "".join(rows) + "</div>"


def more(title_en: str, title_vi: str, inner: str, id_: str = "") -> str:
    """A closed <details> block for tables and extra figures."""
    if not inner.strip():
        return ""
    id_attr = f' id="{id_}"' if id_ else ""
    return (f'<details class="more"{id_attr}><summary>{T(title_en, title_vi)}</summary>'
            f'<div class="more-body">{inner}</div></details>')


SURFACE_VI = {"wet_grass": "cỏ ướt", "wet_sand": "cát ướt", "concrete": "bê tông", "dry_grass": "cỏ khô", "dry_asphalt": "nhựa đường khô"}
SURFACE_EN = {"wet_grass": "wet grass", "wet_sand": "wet sand", "concrete": "concrete", "dry_grass": "dry grass", "dry_asphalt": "dry asphalt"}
CRIT_NAME = {
    "A": ("gain at 0–2 A", "mức tăng ở 0–2 A"),
    "B": ("false alarms on real background", "báo nhầm trên nền thật"),
    "C": ("simulated detection kept", "giữ độ phát hiện mô phỏng"),
    "D": ("C firmware parity", "khớp firmware C"),
}


def build(out_dir: Path | None = None, parent_href: str = "../") -> Path:
    out_dir = out_dir or (ROOT / "docs")
    fig_dir = out_dir / "figures"
    copied_figs, copied_data = copy_assets(out_dir)
    up = esc(parent_href)

    lt = load_json(ROOT / "circuit" / "ltspice_results.json") or {}
    m = load_json(RESULTS / "metrics.json") or {}
    ve = load_json(RESULTS / "real_vehif.json") or {}
    p15 = load_json(RESULTS / "phase15_vehif.json") or {}
    cv = load_json(RESULTS / "c_firmware_verify.json") or {}
    prov = load_json(RESULTS / "provenance" / "manifest.json") or {}

    setup, model, ml = m.get("setup", {}), m.get("model", {}), m.get("test_ml_int8", {})
    base = m.get("test_baselines", {})
    b51, bh3 = base.get("residual_overcurrent_51N", {}), base.get("third_harmonic_level", {})
    loso, uw = m.get("leave_one_surface_out", {}), m.get("unseen_arc_welder", {})
    rf, bg = ve.get("real_faults", {}), ve.get("background_recordings", {})
    fsa = p15.get("few_shot_adaptation", {})
    z0, byf = fsa.get("zero_shot_phase0", {}), fsa.get("by_fraction", {})
    fracs = sorted(byf, key=float)
    top = fracs[-1] if fracs else None
    jtop = byf.get(top, {}).get("joint_mlp_int8", {}) if top else {}
    top_pc = f"{float(top) * 100:.0f}%" if top else "—"
    crit = p15.get("criteria", {})
    freq = p15.get("freq_50hz_vs_60hz", {})
    ac, design = lt.get("ac", {}), lt.get("design", {})
    tran = lt.get("transient_30A_rms_plus_15pct_3rd_plus_9kHz", {})
    tool = (lt.get("source") or "LTspice").split(",")[0].strip()
    ct_name = (design.get("ct") or "").split(",")[0].strip()
    filt_name = (design.get("filter") or "").split(",")[0].strip()

    n_feat = len(setup.get("features", []))
    arch = "→".join(str(x) for x in [n_feat, *setup.get("hidden", []), 1]) if n_feat else "—"
    params, nbytes = model.get("params"), model.get("bytes_int8_weights_float_bias")
    surfaces = list(ml.get("by_surface", {}).keys())
    dists = [k for k in ml.get("false_alarm_by_disturbance", {}) if k != "none"]
    n_real, n_bg = rf.get("recordings"), bg.get("recordings")
    real_bins = rf.get("by_peak_fault_current_A_rms", {})
    sim_bins = ve.get("sim_reference_by_arc_current_A_rms", {})
    low_n = sum(real_bins.get(b, {}).get("n", 0) for b in ("0-1", "1-2"))
    low_share = (low_n / n_real) if n_real else None
    shifts = ve.get("feature_shift_real_vs_sim") or []
    suites = [(k, v) for k, v in cv.items() if isinstance(v, dict) and v.get("compiled")]
    agree_min = min((v.get("decision_agreement", 0) for _, v in suites), default=None)
    err_max = max((v.get("max_abs_prob_error", 0) for _, v in suites), default=None)
    compiler = suites[0][1].get("compiler", "") if suites else ""
    flags = suites[0][1].get("compile_flags", "") if suites else ""
    n_prov = len(prov.get("files", []))
    crit_a_key = next((k for k in crit if k.startswith("P1_5_A")), None)
    crit_a = crit.get(crit_a_key, {}) if crit_a_key else {}
    tgt = re.search(r"ge_(\d+)pp", crit_a_key or "")
    target_pp = int(tgt.group(1)) if tgt else None
    gain_pp = crit_a.get("measured_delta_0_to_2A")
    n_seeds = jtop.get("n_seeds")

    # ---------- title block ----------
    hero = f"""
  <section class="hero" aria-labelledby="title">
    <h1 id="title">{T("Edge high-impedance fault sensor", "Cảm biến biên phát hiện sự cố trở kháng cao")}</h1>
    <p class="subtitle">{T(f"Tier 1 of the self-healing feeder study: a clamp CT, an analog filter and a {num(nbytes, 'd')}-byte int8 network meant for an ESP32-S3, tested on simulated arcs and on real 22 kV vegetation-fault recordings",
                         f"Tầng 1 của nghiên cứu lưới tự phục hồi: biến dòng kẹp, bộ lọc tương tự và một mạng int8 {num(nbytes, 'd')} byte dành cho ESP32-S3, thử trên hồ quang mô phỏng và trên bản ghi sự cố chạm cây 22 kV thật")}</p>
    <p class="author"><a href="https://github.com/chau1912550">Chau Nguyen</a></p>
    <p class="affil">{T("Electrical Engineering student", "Sinh viên Kỹ thuật Điện")}</p>
    <div class="links">
      <a class="lbtn" href="{up}summary/">{T("Summary", "Tóm tắt")}</a>
      <a class="lbtn" href="{up}study/">{T("Paper", "Bài báo")}</a>
      <a class="lbtn" href="{up}index.html">{T("Tier 2 report", "Báo cáo Tầng 2")}</a>
      <a class="lbtn" href="{up}monitor/">{T("Monitor demo", "Demo giám sát")}</a>
      <a class="lbtn" href="https://github.com/chau1912550/self-healing-feeder/tree/main/hif_sensor">{T("Code", "Mã nguồn")}</a>
    </div>
  </section>"""

    # ---------- figure 1: the signal path ----------
    arrow = ('<svg viewBox="0 0 52 14" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" '
             'stroke-linejoin="round"><path d="M1 7h48M43 2l6 5-6 5"/></svg>')
    fig1 = f"""
  <figure class="teaser" aria-labelledby="fig1-cap">
    <div class="pipe">
      <div class="stage">
        <p class="stage-of">{T("Front end", "Mạch đầu vào")}</p>
        <h3>{T("Clamp CT and low-pass filter", "Biến dòng kẹp và lọc thông thấp")}</h3>
        <p class="desc">{T(f"{esc(ct_name)} and a {esc(filt_name)} filter, checked in {esc(tool)}.",
                           f"{esc(vi_part(ct_name))} và bộ lọc {esc(vi_part(filt_name))}, kiểm bằng {esc(tool)}.")}</p>
        <p class="stage-num"><b>{num(ac.get('f_minus3dB_Hz'), ',.1f')} Hz</b>, {T("the −3 dB corner", "tần số cắt −3 dB")}</p>
      </div>
      <div class="flow" aria-hidden="true">{arrow}{T("ADC samples", "mẫu ADC")}</div>
      <div class="stage">
        <p class="stage-of">{T("Features", "Đặc trưng")}</p>
        <h3>{T("Harmonics and cycle-to-cycle change", "Sóng hài và độ thay đổi giữa các chu kỳ")}</h3>
        <p class="desc">{T(f"The ADC samples at {num(design.get('adc_sample_rate_Hz'), ',.0f')} samples/s; every {num(setup.get('window_cycles'), 'd')}-cycle window gives {n_feat} features of harmonic level, asymmetry and randomness.",
                           f"ADC lấy mẫu {num(design.get('adc_sample_rate_Hz'), ',.0f')} mẫu/giây; mỗi cửa sổ {num(setup.get('window_cycles'), 'd')} chu kỳ cho {n_feat} đặc trưng về mức sóng hài, độ bất đối xứng và độ ngẫu nhiên.")}</p>
        <p class="stage-num"><b>{n_feat}</b> {T("features per window", "đặc trưng mỗi cửa sổ")}</p>
      </div>
      <div class="flow" aria-hidden="true">{arrow}{T("features", "đặc trưng")}</div>
      <div class="stage">
        <p class="stage-of">{T("Detector", "Bộ phát hiện")}</p>
        <h3>{T("Tiny int8 network", "Mạng int8 rất nhỏ")}</h3>
        <p class="desc">{T(f"A {arch} network with int8 weights. It raises an alarm after {num(setup.get('persist_windows'), 'd')} windows in a row and sends p_hif and the alarm to Tier 2.",
                           f"Mạng {arch} với trọng số int8. Báo động sau {num(setup.get('persist_windows'), 'd')} cửa sổ liên tiếp và gửi p_hif cùng cờ báo động lên Tầng 2.")}</p>
        <p class="stage-num"><b>{num(nbytes, 'd')} B</b>, {num(params, 'd')} {T("parameters", "tham số")}</p>
      </div>
    </div>
    <figcaption id="fig1-cap"><b>{T("Figure 1.", "Hình 1.")}</b> {T(
        "The signal path of the sensor. The circuit is simulated in LTspice and Python; it has not been built or connected to an energized line.",
        "Đường đi của tín hiệu trong cảm biến. Mạch được mô phỏng bằng LTspice và Python; chưa được hàn hay nối vào đường dây mang điện.")}</figcaption>
    {howread([("Read left to right: what happens to the line current inside the sensor. Each box is one stage: the analog front end, the features, the detector.", "Đọc từ trái sang phải: dòng điện trên dây đi qua cảm biến thế nào. Mỗi ô là một tầng: mạch đầu vào tương tự, đặc trưng, bộ phát hiện."), ("The figure under each box is its key value; the words after it are what it hands to the next box, and the last box sends its two values to Tier 2.", "Số dưới mỗi ô là giá trị chính của tầng đó; chữ phía sau là thứ nó chuyển cho ô kế tiếp, và ô cuối gửi hai giá trị lên Tầng 2.")], ("How to read the figure", "Cách đọc hình"))}
  </figure>"""

    # ---------- abstract + scope ----------
    abstract = f"""
  <section class="sec" aria-labelledby="h-abs">
    <h2 id="h-abs">{T("Abstract", "Tóm tắt")}</h2>
    <div class="col">
      <p class="abstract" data-l="en">This page covers Tier 1 of the study: a sensor meant to sit at a recloser or switch and spot high-impedance faults that draw too little current for a normal relay. A clamp CT and a 4th-order low-pass filter, checked in {esc(tool)}, feed {n_feat} features into a {num(params, 'd')}-parameter int8 network that fits in {num(nbytes, 'd')} bytes. On {num(setup.get('events'), ',d')} simulated events it detects <b>{pct(ml.get('detection_rate'))}</b> of arcing faults at <b>{pct(ml.get('false_alarm_rate_normal'))}</b> false alarms on normal events, where a 51N ground-overcurrent relay detects <b>{pct(b51.get('detection_rate'))}</b>. Run without retraining on {num(n_real, 'd')} real 22 kV, 50 Hz vegetation-fault recordings from the public VeHIF dataset, detection falls to <b>{pct(rf.get('detection_rate'))}</b>. Fine-tuned on {top_pc} of the recordings, it detects <b>{pct(jtop.get('real_detection_mean'))}</b> of the held-out ones, against {pct(z0.get('real_detection_mean'))} before tuning. The compiled C firmware agrees with the Python model on {pct(agree_min)} of the test vectors.</p>
      <p class="abstract" data-l="vi">Trang này trình bày Tầng 1 của nghiên cứu: một cảm biến đặt tại recloser hoặc dao cắt để nhận ra sự cố trở kháng cao, loại sự cố kéo dòng quá nhỏ nên rơ-le thường không thấy. Biến dòng kẹp và bộ lọc thông thấp bậc 4, kiểm bằng {esc(tool)}, đưa {n_feat} đặc trưng vào một mạng int8 {num(params, 'd')} tham số, vừa trong {num(nbytes, 'd')} byte. Trên {num(setup.get('events'), ',d')} sự kiện mô phỏng, mạng phát hiện <b>{pct(ml.get('detection_rate'))}</b> sự cố hồ quang với <b>{pct(ml.get('false_alarm_rate_normal'))}</b> báo nhầm trên sự kiện bình thường, trong khi rơ-le quá dòng chạm đất 51N chỉ phát hiện <b>{pct(b51.get('detection_rate'))}</b>. Chạy thẳng không học lại trên {num(n_real, 'd')} bản ghi sự cố chạm cây thật 22 kV, 50 Hz từ bộ dữ liệu công khai VeHIF, tỉ lệ phát hiện giảm còn <b>{pct(rf.get('detection_rate'))}</b>. Tinh chỉnh trên {top_pc} số bản ghi, mạng phát hiện <b>{pct(jtop.get('real_detection_mean'))}</b> số bản ghi để riêng, so với {pct(z0.get('real_detection_mean'))} trước khi tinh chỉnh. Firmware C đã biên dịch cho quyết định trùng với mô hình Python trên {pct(agree_min)} vector thử.</p>
    </div>
    <div class="scope" role="note">
      <div>
        <h3>{T("Simulated", "Mô phỏng")}</h3>
        <p>{T(f"Emanuel-model arcs on {len(surfaces)} ground surfaces, {len(dists)} kinds of normal disturbance, feeder load, and the CT, filter and ADC front end.",
              f"Hồ quang theo mô hình Emanuel trên {len(surfaces)} loại bề mặt, {len(dists)} loại nhiễu bình thường, tải của lưới, và mạch đầu vào CT, lọc, ADC.")}</p>
      </div>
      <div>
        <h3>{T("Real data, offline", "Dữ liệu thật, ngoại tuyến")}</h3>
        <p>{T(f"{num(n_real, 'd')} VeHIF vegetation-fault recordings and {num(n_bg, 'd')} background recordings (22 kV, 50 Hz, CC0), passed through the simulated front end.",
              f"{num(n_real, 'd')} bản ghi sự cố chạm cây VeHIF và {num(n_bg, 'd')} bản ghi nền (22 kV, 50 Hz, CC0), đưa qua mạch đầu vào mô phỏng.")}</p>
      </div>
      <div>
        <h3>{T("Not done", "Chưa làm")}</h3>
        <p>{T("The board has not been soldered or tested on an energized line, and no utility field data was used. Firmware timing was measured on a PC, not on the ESP32.",
              "Mạch chưa được hàn hay thử trên đường dây mang điện, và chưa dùng dữ liệu hiện trường của điện lực. Thời gian chạy firmware đo trên máy tính, chưa đo trên ESP32.")}</p>
      </div>
    </div>
  </section>"""

    # ---------- result 1: simulated arcs ----------
    surf_groups = [(T(SURFACE_EN.get(s, s), SURFACE_VI.get(s, s)),
                    [ml.get("by_surface", {}).get(s), loso.get(s, {}).get("detection_unseen_surface"), b51.get("by_surface", {}).get(s)])
                   for s in surfaces]
    r1 = f"""
      <article class="result" id="phase0">
        <div>
          <h3>{T("It finds simulated arcs that a ground relay misses", "Mạng tìm ra hồ quang mô phỏng mà rơ-le chạm đất bỏ sót")}</h3>
          <div class="headline"><span class="big">{pct(ml.get('detection_rate'))}</span><span class="vs">{T(f"against {pct(b51.get('detection_rate'))} for a 51N relay", f"so với {pct(b51.get('detection_rate'))} của rơ-le 51N")}</span></div>
          <p data-l="en">Tested on {num(ml.get('hif_records'), 'd')} simulated arcing faults and {num(ml.get('normal_records'), 'd')} normal events held out of training, with the threshold set for {pct(setup.get('false_alarm_budget_val'), 0)} false alarms on validation data. It raises the alarm a median {num(ml.get('delay_cycles_median'), '.0f')} cycles after the fault starts. Trained without one ground surface, it still finds most faults on that surface (Figure 2b).</p>
          <p data-l="vi">Kiểm tra trên {num(ml.get('hif_records'), 'd')} sự cố hồ quang mô phỏng và {num(ml.get('normal_records'), 'd')} sự kiện bình thường không có trong tập học, với ngưỡng đặt cho {pct(setup.get('false_alarm_budget_val'), 0)} báo nhầm trên dữ liệu kiểm định. Báo động sau trung vị {num(ml.get('delay_cycles_median'), '.0f')} chu kỳ kể từ lúc sự cố bắt đầu. Khi học mà bỏ hẳn một loại bề mặt, mạng vẫn tìm được phần lớn sự cố trên bề mặt đó (Hình 2b).</p>
        </div>
        <figure class="fig">
          <div class="panel"><p class="panel-t">{T("(a) Detection on simulated arcing faults", "(a) Tỉ lệ phát hiện hồ quang mô phỏng")}</p>
            {bars([(T("int8 network", "Mạng int8"), ml.get('detection_rate'), ""),
                   (T("51N ground relay", "Rơ-le chạm đất 51N"), b51.get('detection_rate'), "base"),
                   (T("Third-harmonic level", "Mức hài bậc 3"), bh3.get('detection_rate'), "base")])}</div>
          <div class="panel"><p class="panel-t">{T("(b) Detection by ground surface", "(b) Tỉ lệ phát hiện theo bề mặt")}</p>
            {grouped(surf_groups, [("acc", T("trained on all surfaces", "học đủ bề mặt")), ("acc2", T("surface left out of training", "bỏ bề mặt khi học")), ("base", T("51N relay", "rơ-le 51N"))])}</div>
          <figcaption><b>{T("Figure 2.", "Hình 2.")}</b> {T("Simulated test events, int8 network against two conventional detectors.", "Sự kiện mô phỏng để kiểm tra, mạng int8 so với hai cách phát hiện truyền thống.")}</figcaption>
          {howread([('(a) Each bar is one detector: the share of simulated arcing faults it catches. A full track is every one.', '(a) Mỗi thanh là một cách phát hiện: tỉ lệ sự cố hồ quang mô phỏng mà nó bắt được. Thanh kéo đầy là bắt được hết.'), ('(b) One row per ground surface: the network trained on every surface, the network trained with that surface left out, and the ground-fault relay. Close first two bars mean the network copes with a surface it never saw.', '(b) Mỗi hàng là một loại mặt đất: mạng học đủ các bề mặt, mạng học mà bỏ bề mặt đó, và rơ-le chạm đất. Hai thanh đầu gần bằng nhau nghĩa là mạng vẫn xử lý được bề mặt chưa từng thấy.')])}
        </figure>
      </article>"""

    # ---------- result 2: real VeHIF ----------
    jb = jtop.get("by_current_band_mean", {})
    band_keys = [b for b in sim_bins if b in real_bins and (not jb or b in jb)]
    left_out = [b for b in real_bins if b not in band_keys]
    left_n = sum(real_bins[b].get("n", 0) for b in left_out)
    band_groups = [(T(f"{b} A <small>n = {real_bins[b].get('n', 0)}</small>", f"{b} A <small>n = {real_bins[b].get('n', 0)}</small>"),
                    [sim_bins[b].get("detected"), real_bins[b].get("detected"), jb.get(b)]) for b in band_keys]
    s1 = shifts[0] if shifts else {}
    s2 = shifts[1] if len(shifts) > 1 else {}
    r2 = f"""
      <article class="result" id="vehif">
        <div>
          <h3>{T("On real vegetation faults, detection falls", "Trên sự cố chạm cây thật, tỉ lệ phát hiện giảm")}</h3>
          <p data-l="en">Run without retraining on {num(n_real, 'd')} real 22 kV, 50 Hz tree-contact recordings, the network detects <b>{pct(rf.get('detection_rate'))}</b>, against <b>{pct(ve.get('sim_reference_detection_rate'))}</b> on simulated arcs, and raises a false alarm on {pct(bg.get('alarm_rate'))} of the {num(n_bg, 'd')} background recordings. {pct(low_share)} of the real faults peak below 2 A, where the drop is largest (Figure 3). Real tree-contact current is more symmetric than the simulated arc: <code>{esc(s1.get('feature', ''))}</code> shifts by {num(s1.get('shift_in_sim_iqr'), '+.2f')} and <code>{esc(s2.get('feature', ''))}</code> by {num(s2.get('shift_in_sim_iqr'), '+.2f')} of the simulated spread (IQR).</p>
          <p data-l="vi">Chạy thẳng không học lại trên {num(n_real, 'd')} bản ghi chạm cây thật 22 kV, 50 Hz, mạng phát hiện <b>{pct(rf.get('detection_rate'))}</b>, so với <b>{pct(ve.get('sim_reference_detection_rate'))}</b> trên hồ quang mô phỏng; báo nhầm {pct(bg.get('alarm_rate'))} trên {num(n_bg, 'd')} bản ghi nền. {pct(low_share)} số sự cố thật có dòng đỉnh dưới 2 A, nơi mức giảm lớn nhất (Hình 3). Dòng chạm cây thật đối xứng hơn hồ quang mô phỏng: <code>{esc(s1.get('feature', ''))}</code> lệch {num(s1.get('shift_in_sim_iqr'), '+.2f')} và <code>{esc(s2.get('feature', ''))}</code> lệch {num(s2.get('shift_in_sim_iqr'), '+.2f')} độ trải mô phỏng (IQR).</p>
        </div>
        <figure class="fig">
          {grouped(band_groups, [("base", T("simulated arcs", "hồ quang mô phỏng")), ("acc2", T("real, no retraining", "thật, không học lại")), ("acc", T(f"real, adapted on {top_pc}", f"thật, tinh chỉnh {top_pc}"))])}
          <figcaption><b>{T("Figure 3.", "Hình 3.")}</b> {T("Detection by peak fault current. n is the number of real recordings in each band; the adapted model is scored on held-out recordings only.", "Tỉ lệ phát hiện theo dòng sự cố đỉnh. n là số bản ghi thật trong mỗi dải; mô hình đã tinh chỉnh chỉ được chấm trên bản ghi để riêng.")}{T(f" The {', '.join(left_out)} A band ({left_n} real recording) has no adapted result and is not shown.", f" Dải {', '.join(left_out)} A ({left_n} bản ghi thật) không có kết quả tinh chỉnh nên không vẽ.") if left_out else ""}</figcaption>
          {howread([('One group per band of peak fault current, smallest first; n is how many real recordings fall in the band.', 'Mỗi nhóm là một dải dòng sự cố đỉnh, nhỏ nhất ở trên; n là số bản ghi thật trong dải đó.'), ('In each group: simulated arcs, real recordings with no retraining, and real recordings after adaptation. The gap between the first two bars is what the simulator misses.', 'Trong mỗi nhóm: hồ quang mô phỏng, bản ghi thật khi chưa học lại, và bản ghi thật sau tinh chỉnh. Khoảng cách giữa hai thanh đầu là phần mà bộ mô phỏng chưa bắt được.')])}
        </figure>
      </article>"""

    # ---------- result 3: few-shot adaptation ----------
    def frac_label(fr):
        return f"{float(fr) * 100:.0f}%"
    adapt_groups = [(T("no adaptation", "không tinh chỉnh"), [z0.get("real_detection_mean"), z0.get("real_0_to_2A_mean")])]
    adapt_groups += [(T(f"adapted on {frac_label(fr)}", f"tinh chỉnh {frac_label(fr)}"),
                      [byf[fr].get("joint_mlp_int8", {}).get("real_detection_mean"), byf[fr].get("joint_mlp_int8", {}).get("real_0_to_2A_mean")])
                     for fr in fracs]
    chips = ""
    for k in sorted(crit):
        mm = re.match(r"P1_5_([A-Z])", k)
        if not mm:
            continue
        letter = mm.group(1)
        ok = bool(crit[k].get("pass"))
        en, vi = CRIT_NAME.get(letter, (k, k))
        chips += (f'<span class="vchip" data-state="{"PASS" if ok else "FAIL"}">P1.5-{letter} '
                  f'{T(en + (" pass" if ok else " fail"), vi + (" đạt" if ok else " không đạt"))}</span>')
    r3 = f"""
      <article class="result" id="phase15">
        <div>
          <h3>{T("Adapting on a few real recordings helps, but misses its target", "Tinh chỉnh bằng ít bản ghi thật có giúp, nhưng chưa đạt mục tiêu")}</h3>
          <p data-l="en">The same {num(nbytes, 'd')}-byte network was fine-tuned on part of the real recordings and scored on the rest ({esc(fsa.get('split_protocol', ''))}). With {top_pc} of the recordings, detection rises from {pct(z0.get('real_detection_mean'))} to <b>{pct(jtop.get('real_detection_mean'))}</b>, and from {pct(z0.get('real_0_to_2A_mean'))} to <b>{pct(jtop.get('real_0_to_2A_mean'))}</b> below 2 A. That is a gain of {num(gain_pp * 100 if gain_pp is not None else None, '+.1f')} points at low current, short of the +{num(target_pp, 'd')} points set before the run.</p>
          <p data-l="vi">Chính mạng {num(nbytes, 'd')} byte đó được tinh chỉnh trên một phần bản ghi thật và chấm trên phần còn lại ({esc(vi_split(fsa.get('split_protocol', '')))}). Với {top_pc} số bản ghi, tỉ lệ phát hiện tăng từ {pct(z0.get('real_detection_mean'))} lên <b>{pct(jtop.get('real_detection_mean'))}</b>, và từ {pct(z0.get('real_0_to_2A_mean'))} lên <b>{pct(jtop.get('real_0_to_2A_mean'))}</b> ở dưới 2 A. Mức tăng ở dòng thấp là {num(gain_pp * 100 if gain_pp is not None else None, '+.1f')} điểm, chưa tới +{num(target_pp, 'd')} điểm đặt ra trước khi chạy.</p>
          <div class="verdicts">{chips}</div>
          <p class="note">{T("Criteria P1.5-A to D were written before the run (<code>hif_sensor/PLAN_PHASE15.md</code>).", "Tiêu chí P1.5-A đến D được viết trước khi chạy (<code>hif_sensor/PLAN_PHASE15.md</code>).")}</p>
        </div>
        <figure class="fig">
          {grouped(adapt_groups, [("acc", T("all real faults", "mọi sự cố thật")), ("acc2", T("faults below 2 A", "sự cố dưới 2 A"))])}
          <figcaption><b>{T("Figure 4.", "Hình 4.")}</b> {T(f"Detection on held-out real recordings, mean of {num(n_seeds, 'd')} recording-disjoint seeds.", f"Tỉ lệ phát hiện trên bản ghi thật để riêng, trung bình {num(n_seeds, 'd')} lần chia không trùng bản ghi.")}</figcaption>
          {howread([('Each row is how many real recordings went into adaptation, from none up. The two bars are detection on every held-out recording and on those under 2 A.', 'Mỗi hàng là số bản ghi thật đem đi tinh chỉnh, từ không có trở lên. Hai thanh là tỉ lệ phát hiện trên mọi bản ghi để riêng và trên các bản ghi dưới 2 A.'), ('Every row is scored on the same held-out recordings, so the rows can be compared directly.', 'Mọi hàng đều chấm trên cùng phần bản ghi để riêng, nên so trực tiếp được giữa các hàng.')])}
        </figure>
      </article>"""

    # ---------- result 4: front end at 50 and 60 Hz ----------
    hw = [(k, v) for k, v in freq.items() if k.startswith("hardware_")]
    def hw_label(k):
        if "60hz" in k:
            return T("60 Hz, current board", "60 Hz, mạch hiện tại")
        r = re.search(r"R(\d+)p(\d+)", k)
        if r:
            fac = f"{r.group(1)}.{r.group(2)}"
            return T(f"50 Hz, two resistors ×{fac}", f"50 Hz, đổi 2 điện trở ×{fac}")
        return T("50 Hz, same board", "50 Hz, giữ nguyên mạch")
    att_max = max((v.get("attenuation_at_nyquist_dB", 0) for _, v in hw), default=0)
    att_rows = [(hw_label(k), v.get("attenuation_at_nyquist_dB"), "" if "R" in k.split("_")[-1] or "60hz" in k else "base") for k, v in hw]
    v60 = freq.get("vehif_250_resampled_60hz", {}).get("detection_rate")
    v50 = freq.get("vehif_250_native_50hz", {}).get("detection_rate")
    att_by = {k: v.get("attenuation_at_nyquist_dB") for k, v in hw}
    a60 = next((v for k, v in att_by.items() if "60hz" in k), None)
    a50 = next((v for k, v in att_by.items() if "same_pcb" in k), None)
    a50r = next((v for k, v in att_by.items() if "retuned" in k), None)
    fe_rows = "".join(
        f"<tr><td>{hw_label(k)}</td><td>{num(v.get('adc_sample_rate_Hz'), ',.0f')}</td><td>{num(v.get('nyquist_Hz'), ',.0f')}</td>"
        f"<td>{num(v.get('f_minus3dB_Hz'), ',.1f')}</td><td>{num(v.get('attenuation_at_nyquist_dB'), '.2f')}</td>"
        f"<td>{num(v.get('phase_lag_at_f1_deg'), '.2f')}</td><td>{num(v.get('harmonics_within_3dB'), 'd')}</td><td>{num(v.get('window_8cycles_ms'), '.1f')}</td></tr>"
        for k, v in hw)
    fe_table = (f'<div class="tw"><table><thead><tr><th>{T("Board and grid", "Mạch và lưới")}</th><th>{T("ADC rate (Hz)", "Tốc độ ADC (Hz)")}</th>'
                f'<th>Nyquist (Hz)</th><th>{T("−3 dB (Hz)", "−3 dB (Hz)")}</th><th>{T("Loss at Nyquist (dB)", "Suy giảm ở Nyquist (dB)")}</th>'
                f'<th>{T("Phase lag (°)", "Lệch pha (°)")}</th><th>{T("Harmonics kept", "Số hài giữ")}</th><th>{T("Window (ms)", "Cửa sổ (ms)")}</th></tr></thead>'
                f'<tbody>{fe_rows}</tbody></table></div>') if hw else ""
    r4 = f"""
      <article class="result" id="frontend">
        <div>
          <h3>{T("The board also fits 50 Hz grids after two resistor changes", "Mạch dùng được cho lưới 50 Hz sau khi đổi hai điện trở")}</h3>
          <p data-l="en">{esc(tool)} puts the filter's −3 dB corner at {num(ac.get('f_minus3dB_Hz'), ',.1f')} Hz. In the recorded 50/60 Hz run behind Figure 5, its loss at the Nyquist frequency of a 60 Hz grid is {num(a60, '.1f')} dB; a test current keeps the ADC pin between {num(tran.get('adc_pin_min_V'), '.3f')} and {num(tran.get('adc_pin_max_V'), '.3f')} V. On a 50 Hz grid such as Vietnam's, the same board loses only {num(a50, '.1f')} dB at Nyquist; scaling two resistors brings it back to {num(a50r, '.1f')} dB (Figure 5). On the paired VeHIF test, detection is {pct(v60)} at 60 Hz and {pct(v50)} at 50 Hz.</p>
          <p data-l="vi">{esc(tool)} cho tần số cắt −3 dB của bộ lọc ở {num(ac.get('f_minus3dB_Hz'), ',.1f')} Hz. Trong lần chạy 50/60 Hz đã ghi (số của Hình 5), mức suy giảm tại tần số Nyquist của lưới 60 Hz là {num(a60, '.1f')} dB; với dòng thử, chân ADC nằm trong {num(tran.get('adc_pin_min_V'), '.3f')} đến {num(tran.get('adc_pin_max_V'), '.3f')} V. Trên lưới 50 Hz như ở Việt Nam, giữ nguyên mạch thì chỉ suy giảm {num(a50, '.1f')} dB ở Nyquist; đổi hai điện trở đưa lại {num(a50r, '.1f')} dB (Hình 5). Trên phép thử VeHIF đối cặp, tỉ lệ phát hiện là {pct(v60)} ở 60 Hz và {pct(v50)} ở 50 Hz.</p>
        </div>
        <figure class="fig">
          {bars(att_rows, vmax=att_max, fmt=lambda v: f"{v:.1f} dB")}
          <figcaption><b>{T("Figure 5.", "Hình 5.")}</b> {T("How much the anti-alias filter cuts at the Nyquist frequency (more is better). Values from the recorded 50/60 Hz run.", "Mức bộ lọc chống răng cưa cắt tại tần số Nyquist (càng lớn càng tốt). Số lấy từ lần chạy 50/60 Hz đã ghi.")}</figcaption>
          {howread([('Each bar is how much the filter cuts at the Nyquist frequency of that board and grid, in dB. A longer bar keeps more of the aliasing out.', 'Mỗi thanh là mức bộ lọc cắt tại tần số Nyquist của mạch và lưới đó, tính bằng dB. Thanh càng dài thì càng ít nhiễu răng cưa lọt vào.'), ('Grey is the same board moved to a 50 Hz grid unchanged; compare it with the bar after the two resistor changes.', 'Thanh xám là cùng mạch đem sang lưới 50 Hz mà không đổi gì; so nó với thanh sau khi đổi hai điện trở.')])}
        </figure>
      </article>"""

    # ---------- result 5: C firmware ----------
    checks = "".join(
        f'<li><span>{T(f"{esc(v.get("header", ""))}, {num(v.get("vectors_tested"), "d")} test vectors", f"{esc(v.get("header", ""))}, {num(v.get("vectors_tested"), "d")} vector thử")}'
        f'<span class="src">{T("max difference", "sai khác lớn nhất")} {num(v.get("max_abs_prob_error"), ".1e")}, {num(v.get("host_latency_us_per_inference"), ".2f")} µs {T("per run on a PC", "mỗi lần chạy trên máy tính")}</span></span>'
        f'<b>{pct(v.get("decision_agreement"))}</b></li>'
        for _, v in suites)
    r5 = f"""
      <article class="result" id="firmware">
        <div>
          <h3>{T("The C firmware makes the same decisions as the Python model", "Firmware C cho cùng quyết định với mô hình Python")}</h3>
          <p data-l="en"><code>firmware/hif_infer.c</code> was compiled with {esc(compiler)} using <code>{esc(flags)}</code> and run on the exported test vectors. Its alarm decisions match the Python int8 model on {pct(agree_min)} of them, with probabilities within {num(err_max, '.1e')}. The alarm persistence logic was checked too.</p>
          <p data-l="vi"><code>firmware/hif_infer.c</code> được biên dịch bằng {esc(compiler)} với <code>{esc(flags)}</code> và chạy trên các vector thử đã xuất. Quyết định báo động trùng với mô hình int8 Python trên {pct(agree_min)} vector, xác suất lệch không quá {num(err_max, '.1e')}. Logic giữ báo động qua nhiều cửa sổ cũng đã được kiểm.</p>
        </div>
        <div class="fig"><ul class="checks">{checks}</ul></div>
      </article>"""

    results = f"""
  <section class="sec" aria-labelledby="h-res">
    <h2 id="h-res">{T("Key results", "Kết quả chính")}</h2>
    <div class="results">{r1}{r2}{r3}{r4}{r5}
    </div>
  </section>"""

    # ---------- limits ----------
    b01 = real_bins.get("0-1", {})
    limits = f"""
  <section class="sec" aria-labelledby="h-lim">
    <h2 id="h-lim">{T("Limits and recorded failures", "Giới hạn và thất bại đã ghi nhận")}</h2>
    <ol class="limits col">
      <li class="lim"><h3>{T("1. The weakest real faults are mostly missed", "1. Sự cố thật yếu nhất phần lớn bị bỏ sót")}</h3>
        <p data-l="en">Below 1 A, where {num(b01.get('n'), 'd')} of the {num(n_real, 'd')} real recordings fall, the network without retraining detects {pct(b01.get('detected'))}. Adapting on real data helps but stays short of the target (Figure 4). The two-tier gains shown on the Tier 2 pages use simulated arcs, so they are an upper bound.</p>
        <p data-l="vi">Dưới 1 A, nơi có {num(b01.get('n'), 'd')} trên {num(n_real, 'd')} bản ghi thật, mạng chưa học lại chỉ phát hiện {pct(b01.get('detected'))}. Tinh chỉnh bằng dữ liệu thật có giúp nhưng chưa tới mục tiêu (Hình 4). Mức tăng khi ghép hai tầng trên các trang Tầng 2 dùng hồ quang mô phỏng, nên đó là mức trần.</p></li>
      <li class="lim"><h3>{T("2. An arc welder it never saw raises false alarms", "2. Máy hàn hồ quang chưa từng thấy gây báo nhầm")}</h3>
        <p data-l="en">When the arc-welder disturbance is left out of training, false alarms on it rise from {pct(uw.get('false_alarm_arc_welder_seen'))} to {pct(uw.get('false_alarm_arc_welder_unseen'))}. Loads that look like arcs need to be in the training data.</p>
        <p data-l="vi">Khi bỏ nhiễu máy hàn hồ quang khỏi tập học, báo nhầm với nó tăng từ {pct(uw.get('false_alarm_arc_welder_seen'))} lên {pct(uw.get('false_alarm_arc_welder_unseen'))}. Các tải giống hồ quang cần có trong dữ liệu học.</p></li>
      <li class="lim"><h3>{T("3. Nothing has run on real hardware", "3. Chưa chạy trên phần cứng thật")}</h3>
        <p data-l="en">The CT, filter and ADC exist only in {esc(tool)} and Python, the real recordings went through that simulated front end, and the firmware timing was measured on a PC. A soldered board on an energized line is the next test.</p>
        <p data-l="vi">CT, bộ lọc và ADC mới chỉ có trong {esc(tool)} và Python, bản ghi thật đi qua mạch đầu vào mô phỏng đó, và thời gian chạy firmware đo trên máy tính. Bước thử tiếp theo là mạch hàn thật trên đường dây mang điện.</p></li>
    </ol>
  </section>"""

    # ---------- extra figures and tables ----------
    figs = [
        ("example_waveforms.png", "Simulated arc waveforms (Emanuel model) next to normal disturbances.", "Dạng sóng hồ quang mô phỏng (mô hình Emanuel) cạnh các nhiễu bình thường."),
        ("detection_by_surface.png", "Detection by ground surface: int8 network, 51N relay and third-harmonic level.", "Tỉ lệ phát hiện theo bề mặt: mạng int8, rơ-le 51N và mức hài bậc 3."),
        ("leave_one_surface_out.png", "Detection on a ground surface left out of training.", "Tỉ lệ phát hiện trên bề mặt bị bỏ khỏi tập học."),
        ("detection_vs_current.png", "Simulated detection by fault-current band.", "Tỉ lệ phát hiện mô phỏng theo dải dòng sự cố."),
        ("false_alarm_by_disturbance.png", "False alarms on each kind of normal disturbance.", "Báo nhầm trên từng loại nhiễu bình thường."),
        ("real_detection_by_current.png", "Simulated against real detection by fault-current band.", "Tỉ lệ phát hiện mô phỏng so với thật theo dải dòng."),
        ("real_vs_sim_waveform.png", "A real 22 kV vegetation-fault current next to a simulated dry-grass arc.", "Dòng sự cố chạm cây 22 kV thật cạnh hồ quang cỏ khô mô phỏng."),
        ("real_current_at_first_alarm.png", "Real fault current at the first alarm.", "Dòng sự cố thật tại lần báo động đầu tiên."),
        ("phase15_adaptation.png", "Few-shot adaptation curve over recording-disjoint seeds.", "Đường cong tinh chỉnh ít mẫu qua các lần chia không trùng bản ghi."),
        ("phase15_ablation.png", "Feature-group ablation: simulated against real detection.", "Bỏ từng nhóm đặc trưng: phát hiện mô phỏng so với thật."),
        ("front_end_bode.png", "Front-end frequency response: LTspice against the Python model.", "Đáp ứng tần số mạch đầu vào: LTspice so với mô hình Python."),
        ("phase15_50hz_vs_60hz.png", "Filter margin and the paired VeHIF test at 50 Hz and 60 Hz.", "Biên bộ lọc và phép thử VeHIF đối cặp ở 50 Hz và 60 Hz."),
    ]
    fig_html = "".join(figure_img(fig_dir, f, en, vi, str(i + 6)) for i, (f, en, vi) in enumerate(f for f in figs if (fig_dir / f[0]).exists()))

    ad_rows = (f"<tr><td>{T('no adaptation', 'không tinh chỉnh')}</td><td>0</td><td>{pct(z0.get('real_detection_mean'))}</td>"
               f"<td>{pct(z0.get('real_0_to_2A_mean'))}</td><td>{pct(z0.get('real_bg_fa_mean'))}</td><td>{pct(z0.get('sim_detection_mean'))}</td></tr>")
    for fr in fracs:
        for mkey, en, vi in (("head_recal_int8", "last layer only", "chỉ lớp cuối"), ("joint_mlp_int8", "whole network", "cả mạng")):
            d = byf[fr].get(mkey)
            if d:
                ad_rows += (f"<tr><td>{T(f'{en}, {frac_label(fr)}', f'{vi}, {frac_label(fr)}')}</td><td>{num(d.get('n_adapt_recordings'), 'd')}</td>"
                            f"<td>{pct(d.get('real_detection_mean'))}</td><td>{pct(d.get('real_0_to_2A_mean'))}</td>"
                            f"<td>{pct(d.get('real_bg_fa_mean'))}</td><td>{pct(d.get('sim_detection_mean'))}</td></tr>")
    ad_table = (f'<div class="tw"><table><thead><tr><th>{T("Method", "Cách làm")}</th><th>{T("Real recordings used", "Số bản ghi thật dùng")}</th>'
                f'<th>{T("Real detection", "Phát hiện thật")}</th><th>{T("Below 2 A", "Dưới 2 A")}</th><th>{T("Background false alarms", "Báo nhầm nền")}</th>'
                f'<th>{T("Simulated detection", "Phát hiện mô phỏng")}</th></tr></thead><tbody>{ad_rows}</tbody></table></div>') if fracs else ""
    abl_rows = "".join(
        f"<tr><td><code>{esc(k)}</code></td><td>{num(v.get('n_features'), 'd')}</td><td>{pct(v.get('sim_test', {}).get('detection_rate'))}</td>"
        f"<td>{pct(v.get('real_vehif_50hz', {}).get('detection_rate'))}</td><td>{pct(v.get('real_vehif_50hz', {}).get('detection_rate_0_to_2A'))}</td></tr>"
        for k, v in p15.get("feature_ablation", {}).items())
    abl_table = (f'<div class="tw"><table><thead><tr><th>{T("Feature group", "Nhóm đặc trưng")}</th><th>{T("Features", "Số đặc trưng")}</th>'
                 f'<th>{T("Simulated detection", "Phát hiện mô phỏng")}</th><th>{T("Real detection", "Phát hiện thật")}</th><th>{T("Real, below 2 A", "Thật, dưới 2 A")}</th></tr></thead>'
                 f'<tbody>{abl_rows}</tbody></table></div>') if abl_rows else ""
    shift_rows = "".join(
        f"<tr><td><code>{esc(s.get('feature', ''))}</code></td><td>{num(s.get('sim_median'), '.4f')}</td><td>{num(s.get('real_median'), '.4f')}</td>"
        f"<td>{num(s.get('shift_in_sim_iqr'), '+.2f')}</td></tr>" for s in shifts[:8])
    shift_table = (f'<div class="tw"><table><thead><tr><th>{T("Feature", "Đặc trưng")}</th><th>{T("Simulated median", "Trung vị mô phỏng")}</th>'
                   f'<th>{T("Real median", "Trung vị thật")}</th><th>{T("Shift (IQR)", "Độ lệch (IQR)")}</th></tr></thead><tbody>{shift_rows}</tbody></table></div>') if shift_rows else ""
    prov_rows = "".join(
        f"<tr><td><code>{esc(i.get('path', ''))}</code></td><td><code>{esc(i.get('sha256', '')[:16])}…</code></td>"
        f"<td>{esc(i.get('description', ''))}</td></tr>" for i in prov.get("files", []))
    prov_table = (f'<div class="tw"><table><thead><tr><th>{T("File", "File")}</th><th>SHA-256</th>'
                  f'<th>{T("What it is", "Nội dung")}</th></tr></thead><tbody>{prov_rows}</tbody></table></div>') if prov_rows else ""
    data_links = "".join(f'<li><a href="data/{esc(name)}">{esc(name)}</a></li>' for name, _ in copied_data)

    details = f"""
  <section class="sec" aria-labelledby="h-more">
    <h2 id="h-more">{T("Figures, tables and files", "Hình, bảng và file")}</h2>
    <div class="col">
      {more("All result figures", "Tất cả hình kết quả", fig_html, "deep-figures")}
      {more("Front end at 50 Hz and 60 Hz", "Mạch đầu vào ở 50 Hz và 60 Hz", fe_table, "deep-bode")}
      {more("Few-shot adaptation, every fraction", "Tinh chỉnh ít mẫu, mọi tỉ lệ", ad_table, "deep-phase15")}
      {more("Feature-group ablation", "Bỏ từng nhóm đặc trưng", abl_table, "deep-ablation")}
      {more("Features that shift most on real data", "Đặc trưng lệch nhiều nhất trên dữ liệu thật", shift_table, "deep-shift")}
      {more(f"SHA-256 record of {n_prov} result files", f"Bản ghi SHA-256 của {n_prov} file kết quả", prov_table, "deep-sha")}
    </div>
  </section>

  <section class="sec" id="evidence" aria-labelledby="h-rep">
    <h2 id="h-rep">{T("Reproduce", "Tái lập")}</h2>
    <div class="two">
      <div>
        <h3>{T("Check every file on your machine", "Tự kiểm tra mọi file trên máy")}</h3>
        <p>{T(f"The first command re-hashes the {n_prov} recorded result files; the second runs the tests.", f"Lệnh đầu băm lại {n_prov} file kết quả đã ghi; lệnh thứ hai chạy các bài test.")}</p>
        <pre class="code">cd hif_sensor
python -m hif.provenance --verify
python -m pytest -v tests/test_hif.py</pre>
      </div>
      <div>
        <h3>{T("Download the result files", "Tải các file kết quả")}</h3>
        <ul class="files">{data_links}</ul>
      </div>
    </div>
  </section>"""

    page = TEMPLATE
    for key, val in {"HERO": hero, "FIG1": fig1, "ABSTRACT": abstract, "RESULTS": results, "LIMITS": limits,
                     "DETAILS": details, "UP": up}.items():
        page = page.replace(f"@@{key}@@", val)
    out = out_dir / "index.html"
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({len(copied_figs)} figures, {len(copied_data)} data files)")
    return out


# Placeholders are @@NAME@@ so the CSS and JS below need no brace escaping.
TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Edge HIF Sensor: Tier 1</title>
<meta name="description" content="Tier 1 of the self-healing feeder study: a clamp-CT front end and a 504-byte int8 network for high-impedance fault detection, tested on simulated arcs and real 22 kV VeHIF recordings. English and Vietnamese.">
<meta name="color-scheme" content="light dark">
<link rel="icon" href="data:,">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;500;600;700&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;0,8..60,700;1,8..60,400&display=swap">
<style>
:root {
  color-scheme: light;
  --bg: #fbfaf7; --surface: #ffffff; --fg: #1c1c1a; --fg2: #45443f; --muted: #6f6d66;
  --rule: #dedbd2; --rule2: #ebe8e0; --soft: #f2f0ea; --track: #e9e6de; --base: #a3a097;
  --accent: #1f4e9c; --accent2: #c0642a;
  --ok: #2c7a4b; --ok-soft: rgba(44, 122, 75, 0.11);
  --bad: #b3342b; --bad-soft: rgba(179, 52, 43, 0.09);
  --serif: "Source Serif 4", "Source Serif Pro", Georgia, "Times New Roman", serif;
  --sans: "Source Sans 3", "Source Sans Pro", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --mono: ui-monospace, "Cascadia Mono", Consolas, Menlo, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --bg: #141412; --surface: #1c1c1a; --fg: #ecebe6; --fg2: #c9c7bf; --muted: #9b998f;
    --rule: #34332f; --rule2: #2a2926; --soft: #22221f; --track: #2d2c29; --base: #7f7d76;
    --accent: #8fb3ee; --accent2: #e39a63;
    --ok: #5cc28a; --ok-soft: rgba(92, 194, 138, 0.13);
    --bad: #f07a6e; --bad-soft: rgba(240, 122, 110, 0.13);
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --bg: #141412; --surface: #1c1c1a; --fg: #ecebe6; --fg2: #c9c7bf; --muted: #9b998f;
  --rule: #34332f; --rule2: #2a2926; --soft: #22221f; --track: #2d2c29; --base: #7f7d76;
  --accent: #8fb3ee; --accent2: #e39a63;
  --ok: #5cc28a; --ok-soft: rgba(92, 194, 138, 0.13);
  --bad: #f07a6e; --bad-soft: rgba(240, 122, 110, 0.13);
}
html[lang="vi"] [data-l="en"], html:not([lang="vi"]) [data-l="vi"] { display: none !important; }
* { box-sizing: border-box; }
html { scroll-padding-top: 64px; -webkit-text-size-adjust: 100%; }
body { margin: 0; background: var(--bg); color: var(--fg); font: 16px/1.6 var(--sans); text-rendering: optimizeLegibility; -webkit-font-smoothing: antialiased; }
a { color: var(--accent); text-decoration-thickness: 1px; text-underline-offset: 2px; }
code { font: 0.86em var(--mono); background: var(--soft); padding: 1px 5px; border-radius: 4px; word-break: break-word; }
b, strong { font-weight: 650; color: var(--fg); }
.skip { position: absolute; left: -999px; }
.skip:focus { left: 8px; top: 8px; z-index: 50; background: var(--surface); padding: 6px 10px; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; border-radius: 3px; }

.bar { position: sticky; top: env(safe-area-inset-top, 0px); z-index: 20; background: color-mix(in srgb, var(--bg) 90%, transparent);
  backdrop-filter: saturate(1.2) blur(8px); border-bottom: 1px solid var(--rule2); }
.bar-in { max-width: 1080px; margin: 0 auto; padding: 8px 20px; display: flex; align-items: center; gap: 18px; }
.brand { font-weight: 700; color: var(--fg); text-decoration: none; font-size: 15px; white-space: nowrap; }
.bar-nav { display: flex; gap: 16px; font-size: 14.5px; }
.bar-nav a { color: var(--fg2); text-decoration: none; }
.bar-nav a:hover { color: var(--accent); text-decoration: underline; }
.bar-nav a[aria-current="page"] { color: var(--fg); font-weight: 650; }
.bar-ctrl { margin-left: auto; display: flex; gap: 8px; align-items: center; }
.seg { display: inline-flex; border: 1px solid var(--rule); border-radius: 6px; overflow: hidden; }
.seg button { font: 600 13px var(--sans); border: 0; background: transparent; color: var(--fg2); padding: 5px 10px; cursor: pointer; }
.seg button[aria-pressed="true"] { background: var(--fg); color: var(--bg); }
.tbtn { font: 600 13px var(--sans); border: 1px solid var(--rule); background: transparent; color: var(--fg2); padding: 5px 10px; border-radius: 6px; cursor: pointer; white-space: nowrap; }
.tbtn:hover { border-color: var(--fg2); color: var(--fg); }

.wrap { max-width: 1080px; margin: 0 auto; padding-inline: 20px; }
.col { max-width: 760px; margin-inline: auto; }
.hero { text-align: center; padding-block: 60px 34px; }
h1 { font: 700 clamp(34px, 5.4vw, 54px)/1.06 var(--serif); letter-spacing: -0.018em; margin: 0 auto 12px; max-width: 18ch; text-wrap: balance; }
.subtitle { font: 400 clamp(18px, 2.3vw, 22px)/1.42 var(--serif); color: var(--fg2); max-width: 46ch; margin: 0 auto; text-wrap: balance; }
.author { margin: 22px 0 0; font-size: 17px; }
.author a { color: var(--fg); font-weight: 650; text-decoration: none; border-bottom: 1px solid var(--rule); }
.affil { margin: 2px 0 0; color: var(--muted); font-size: 14.5px; }
.links { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; margin-top: 24px; }
.lbtn { display: inline-block; padding: 8px 15px; border-radius: 6px; background: var(--fg); color: var(--bg); font: 600 15px/1.2 var(--sans); text-decoration: none; transition: background-color 0.15s ease; }
.lbtn:hover { background: var(--accent); }

.teaser { margin: 0; padding-block: 22px 16px; border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule); }
.pipe { display: grid; grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr) auto minmax(0, 1fr); align-items: stretch; }
.stage { display: flex; flex-direction: column; }
.stage-of { margin: 0; font-size: 13.5px; color: var(--muted); }
.stage h3 { font: 650 19px/1.25 var(--serif); margin: 2px 0 8px; }
.stage p.desc { margin: 0; font-size: 14.5px; line-height: 1.5; color: var(--fg2); }
.stage-num { margin: auto 0 0; padding-top: 12px; font-size: 13.5px; color: var(--muted); line-height: 1.4; }
.stage-num b { font: 700 21px/1.1 var(--sans); color: var(--fg); }
.flow { display: flex; flex-direction: column; align-items: center; gap: 4px; padding: 40px 14px 0; color: var(--muted); font: 600 12px/1.25 var(--mono); text-align: center; min-width: 96px; }
.flow svg { width: 52px; height: 14px; color: var(--fg2); }
figcaption { font-size: 14px; color: var(--muted); margin: 14px 0 0; line-height: 1.55; }
.howread { margin: 12px 0 0; padding: 10px 14px; border: 1px solid var(--rule); border-radius: 8px; background: var(--soft, var(--surface)); font-size: 14px; color: var(--fg2, var(--fg)); line-height: 1.5; }
.howread .hr-h { margin: 0 0 4px; font-weight: 600; color: var(--fg); }
.howread ul { margin: 0; padding-left: 18px; }
.howread li { margin: 3px 0; }
figcaption b { color: var(--fg); }

.sec { padding-block: 48px 4px; }
.sec > h2 { font: 700 clamp(25px, 3.1vw, 31px)/1.2 var(--serif); text-align: center; margin: 0 0 22px; letter-spacing: -0.01em; }
.abstract { font: 400 18px/1.68 var(--serif); color: var(--fg2); margin: 0; text-align: justify; hyphens: auto; }
.abstract b { font-weight: 600; }
.scope { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); margin: 28px auto 0; }
.scope > div { padding: 2px 20px; }
.scope > div + div { border-left: 1px solid var(--rule); }
.scope > div:first-child { padding-left: 0; }
.scope h3 { font: 650 15px/1.3 var(--sans); color: var(--fg); margin: 0 0 4px; }
.scope p { margin: 0; font-size: 14.5px; line-height: 1.5; color: var(--fg2); }

.result { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.08fr); gap: 36px; align-items: start; padding-block: 30px; border-top: 1px solid var(--rule2); }
.results > .result:first-child { border-top: 0; padding-top: 4px; }
.result h3 { font: 650 23px/1.25 var(--serif); margin: 0 0 12px; text-wrap: balance; }
.result p { margin: 0 0 10px; color: var(--fg2); }
.headline { display: flex; align-items: baseline; gap: 6px 12px; flex-wrap: wrap; margin: 0 0 12px; }
.big { font: 700 48px/1 var(--sans); letter-spacing: -0.025em; color: var(--fg); font-variant-numeric: tabular-nums; }
.vs { color: var(--muted); font-size: 15px; }
.fig { margin: 0; border-top: 1px solid var(--rule); padding-top: 14px; }
.panel + .panel { margin-top: 18px; }
.panel-t { font: 650 13px/1.35 var(--sans); color: var(--fg); margin: 0 0 8px; }
.bars { display: grid; gap: 10px; }
.brow { display: grid; grid-template-columns: minmax(96px, 36%) minmax(0, 1fr) 62px; gap: 10px; align-items: center; font-size: 13.5px; line-height: 1.25; }
.blab { color: var(--fg2); }
.blab small { color: var(--muted); font-size: 11.5px; margin-left: 4px; }
.btrack { height: 12px; background: var(--track); border-radius: 2px; position: relative; overflow: hidden; display: block; }
.bfill { position: absolute; inset: 0 auto 0 0; background: var(--accent); border-radius: 2px; }
.bfill.base { background: var(--base); }
.bfill.acc { background: var(--accent); }
.bfill.acc2 { background: var(--accent2); }
.bval { font: 650 13.5px var(--sans); text-align: right; font-variant-numeric: tabular-nums; color: var(--fg); }
.legend { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12.5px; color: var(--muted); margin: 0 0 10px; }
.legend i { display: inline-block; width: 12px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; background: var(--accent); }
.legend i.base { background: var(--base); }
.legend i.acc2 { background: var(--accent2); }
.gbars { display: grid; gap: 10px; }
.grow { display: grid; grid-template-columns: minmax(96px, 30%) minmax(0, 1fr); gap: 10px; align-items: center; font-size: 13.5px; }
.glines { display: grid; gap: 3px; }
.gline { display: grid; grid-template-columns: minmax(0, 1fr) 52px; gap: 8px; align-items: center; }
.gline .btrack { height: 8px; }
.gline .bval { font-size: 12.5px; font-weight: 600; }
.verdicts { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 12px; }
.vchip { font: 650 12.5px/1.3 var(--sans); padding: 2px 8px; border-radius: 4px; background: var(--soft); color: var(--fg2); }
.vchip[data-state="PASS"] { background: var(--ok-soft); color: var(--ok); }
.vchip[data-state="FAIL"] { background: var(--bad-soft); color: var(--bad); }
.note { font-size: 13px; color: var(--muted); margin: 10px 0 0; line-height: 1.45; }
.checks { list-style: none; margin: 0; padding: 0; }
.checks li { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 14px; padding: 9px 0; border-top: 1px solid var(--rule2); font-size: 14px; color: var(--fg2); line-height: 1.4; }
.checks li:first-child { border-top: 0; padding-top: 0; }
.checks b { font: 650 15px var(--sans); text-align: right; white-space: nowrap; }
.checks .src { display: block; font-size: 12.5px; color: var(--muted); margin-top: 2px; }

.limits { margin: 0 auto; padding: 0; list-style: none; }
.lim { padding-block: 16px; border-top: 1px solid var(--rule2); }
.lim:first-child { border-top: 0; padding-top: 0; }
.lim h3 { font: 650 19px/1.3 var(--serif); margin: 0 0 6px; }
.lim p { margin: 0; font-size: 15.5px; color: var(--fg2); }

details.more { border-top: 1px solid var(--rule2); }
details.more:last-child { border-bottom: 1px solid var(--rule2); }
details.more summary { cursor: pointer; padding: 12px 0; font: 650 16px/1.35 var(--sans); color: var(--fg); list-style: none; }
details.more summary::-webkit-details-marker { display: none; }
details.more summary::before { content: "+"; display: inline-block; width: 1.2em; color: var(--muted); }
details.more[open] summary::before { content: "−"; }
.more-body { padding: 0 0 18px; }
.pfig { margin: 0 0 22px; }
.pfig img { display: block; width: 100%; height: auto; border-radius: 4px; background: #fff; border: 1px solid var(--rule2); }
.tw { overflow-x: auto; }
.tw table { width: 100%; border-collapse: collapse; font-size: 13.5px; font-variant-numeric: tabular-nums; }
.tw th { font: 650 12.5px var(--sans); color: var(--muted); text-align: left; padding: 0 10px 6px 0; border-bottom: 1px solid var(--rule); white-space: nowrap; }
.tw td { padding: 7px 10px 7px 0; border-bottom: 1px solid var(--rule2); color: var(--fg2); vertical-align: top; }

.two { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 36px; align-items: start; }
.two h3 { font: 650 18px/1.3 var(--serif); margin: 0 0 10px; }
.two p { margin: 0 0 12px; color: var(--fg2); font-size: 15px; }
pre.code { background: var(--soft); border-radius: 6px; padding: 14px 16px; font: 13px/1.65 var(--mono); color: var(--fg); overflow-x: auto; margin: 0; white-space: pre; }
.files { margin: 0; padding: 0; list-style: none; columns: 2; column-gap: 20px; font-size: 14px; }
.files li { padding: 3px 0; break-inside: avoid; }
footer { margin-top: 52px; border-top: 1px solid var(--rule2); padding-block: 22px 40px; color: var(--muted); font-size: 13.5px; text-align: center; }

@media (max-width: 900px) {
  .result, .two { grid-template-columns: minmax(0, 1fr); gap: 20px; }
}
@media (max-width: 820px) {
  .pipe { grid-template-columns: minmax(0, 1fr); }
  .flow { flex-direction: row; gap: 10px; padding: 12px 0; min-width: 0; justify-content: flex-start; }
  .flow svg { transform: rotate(90deg); width: 30px; }
  .scope { grid-template-columns: minmax(0, 1fr); }
  .scope > div, .scope > div:first-child { padding: 12px 0; }
  .scope > div + div { border-left: 0; border-top: 1px solid var(--rule); }
}
@media (max-width: 760px) {
  .bar-nav { display: none; }
  .bar { position: static; }
  .hero { padding-block: 40px 26px; }
  .abstract { text-align: left; font-size: 17px; }
  .big { font-size: 40px; }
  .files { columns: 1; }
}
@media (max-width: 480px) {
  .lbtn { padding: 7px 12px; font-size: 14px; }
  .grow { grid-template-columns: minmax(0, 1fr); gap: 4px; }
}
@media (prefers-reduced-motion: reduce) { .lbtn { transition: none; } }
@media print { .bar, .links { display: none !important; } details.more { break-inside: avoid; } }

/* project bar on a phone: links on their own line, scrolling sideways (same on every page) */
@media (max-width: 760px) {
  .bar-in { flex-wrap: wrap; row-gap: 4px; }
  .bar-nav { display: flex !important; order: 3; flex-basis: 100%; overflow-x: auto; gap: 14px; white-space: nowrap;
    padding-bottom: 2px; scrollbar-width: none; }
  .bar-nav a { padding-block: 6px; }
}
</style>
<script>
  (function () {
    var r = document.documentElement, q = new URLSearchParams(location.search);
    var g = function (k) { try { return localStorage.getItem(k); } catch (e) { return null; } };
    var t = q.get("theme") || g("shf-theme");
    if (t === "light" || t === "dark") r.dataset.theme = t;
    var l = q.get("lang") || g("shf-lang") || "en";
    r.lang = l === "vi" ? "vi" : "en";
  })();
</script>
</head>
<body>
<a class="skip" href="#main"><span data-l="en">Skip to content</span><span data-l="vi">Bỏ qua thanh trên</span></a>
<header class="bar">
  <div class="bar-in">
    <a class="brand" href="@@UP@@index.html">Self-Healing Feeder</a>
    <nav class="bar-nav" aria-label="Project pages">
      <a href="@@UP@@index.html"><span data-l="en">Report</span><span data-l="vi">Báo cáo</span></a>
      <a href="@@UP@@model/"><span data-l="en">Model</span><span data-l="vi">Mô hình</span></a>
      <a href="@@UP@@lab/"><span data-l="en">Lab</span><span data-l="vi">Thực hành</span></a>
      <a href="@@UP@@study/"><span data-l="en">Paper</span><span data-l="vi">Bài báo</span></a>
      <a href="@@UP@@summary/"><span data-l="en">Summary</span><span data-l="vi">Tóm tắt</span></a>
      <a href="./" aria-current="page"><span data-l="en">HIF sensor</span><span data-l="vi">Cảm biến HIF</span></a>
      <a href="@@UP@@monitor/"><span data-l="en">Monitor</span><span data-l="vi">Giám sát</span></a>
    </nav>
    <div class="bar-ctrl">
      <button type="button" class="tbtn" id="view-all" aria-pressed="false"><span data-l="en">Open all</span><span data-l="vi">Mở tất cả</span></button>
      <div class="seg" role="group" aria-label="Language">
        <button type="button" data-set-lang="en">EN</button>
        <button type="button" data-set-lang="vi">VI</button>
      </div>
      <button type="button" class="tbtn" id="theme-btn" title="Theme">Auto</button>
    </div>
  </div>
</header>
<main id="main">
<div class="wrap">
@@HERO@@
@@FIG1@@
@@ABSTRACT@@
@@RESULTS@@
@@LIMITS@@
@@DETAILS@@
</div>
</main>
<footer>
  <div class="wrap">
    <p><span data-l="en">A simulation study by an electrical engineering student. The sensor front end is simulated in LTspice and Python; the VeHIF recordings were evaluated offline.</span><span data-l="vi">Nghiên cứu mô phỏng của một sinh viên kỹ thuật điện. Mạch đầu vào của cảm biến được mô phỏng bằng LTspice và Python; các bản ghi VeHIF được đánh giá ngoại tuyến.</span></p>
  </div>
</footer>
<script>
(function () {
  "use strict";
  var root = document.documentElement;
  var store = {
    get: function (k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
    set: function (k, v) { try { localStorage.setItem(k, v); } catch (e) {} }
  };
  var params = new URLSearchParams(location.search);
  function setLang(l, save) {
    root.lang = l === "vi" ? "vi" : "en";
    document.title = root.lang === "vi" ? "Cảm biến HIF biên: Tầng 1" : "Edge HIF Sensor: Tier 1";
    document.querySelectorAll("[data-set-lang]").forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.setLang === root.lang)); });
    if (save) {
      store.set("shf-lang", root.lang);
      try { var u = new URL(location.href); u.searchParams.set("lang", root.lang); history.replaceState(null, "", u); } catch (e) {}
    }
  }
  document.querySelectorAll("[data-set-lang]").forEach(function (b) { b.addEventListener("click", function () { setLang(b.dataset.setLang, true); applyTheme(); }); });
  setLang(root.lang, false);
  var theme = ["auto", "light", "dark"].indexOf(params.get("theme")) >= 0 ? params.get("theme") : (store.get("shf-theme") || "auto");
  var tbtn = document.getElementById("theme-btn");
  function applyTheme() {
    if (theme === "auto") root.removeAttribute("data-theme"); else root.dataset.theme = theme;
    var labels = root.lang === "vi" ? { auto: "Tự động", light: "Sáng", dark: "Tối" } : { auto: "Auto", light: "Light", dark: "Dark" };
    tbtn.textContent = labels[theme];
  }
  tbtn.addEventListener("click", function () { theme = { auto: "light", light: "dark", dark: "auto" }[theme]; store.set("shf-theme", theme); applyTheme(); });
  applyTheme();
  var vb = document.getElementById("view-all");
  function setAll(on) {
    document.querySelectorAll("details.more").forEach(function (d) { d.open = on; });
    vb.setAttribute("aria-pressed", String(on));
    vb.innerHTML = on ? '<span data-l="en">Close all</span><span data-l="vi">Thu gọn</span>' : '<span data-l="en">Open all</span><span data-l="vi">Mở tất cả</span>';
  }
  vb.addEventListener("click", function () { setAll(vb.getAttribute("aria-pressed") !== "true"); });
  if (params.get("full") === "1") setAll(true);
  addEventListener("beforeprint", function () { setAll(true); });
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None, help="Output directory (default: docs/)")
    # inside self-healing-feeder (hif_sensor/) the site's other pages sit one folder up; in the standalone
    # hif-sensor repo they do not exist, so the links go to the published site instead
    site = "../" if (ROOT.parent / "shf").is_dir() else "https://chau1912550.github.io/self-healing-feeder/"
    ap.add_argument("--parent-href", default=site, help="Link back to the Tier-2 FLISR site root")
    args = ap.parse_args()
    build(args.out, args.parent_href)
