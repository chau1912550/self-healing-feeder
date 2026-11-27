"""Bank of real arc-current waveform shapes from the VeHIF recordings (research/hif-fusion-realistic/PLAN.md, Appendix V).

Reads the same 250 valid fault recordings that Tier-1 Phase 1 used (hif_sensor/real_data_test.py, SEED = 7), channel
`current_lf`; removes the mean; resamples so one 50 Hz cycle = 2048 samples (each real cycle is treated as one 60 Hz
cycle, as in Phase 1.5 "60 Hz resampled"); keeps the 48-cycle segment centred on the largest 20-cycle RMS; and scales
it to unit RMS. Only the shape is used later: the fusion study scales it by the OpenDSS fault current of each device.

    python -u scripts/build_vehif_arc_bank.py --h5 /kaggle/input/.../hif_vegetation_dataset.h5

Writes data/generated/vehif_arc_bank.npz (not in git; it is an intermediate input, not a result).
The VeHIF file is only on Kaggle (dougpsg/highimpedance-vegetation-fault-data-set, CC0).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "hif_sensor"))

import real_data_test as rdt  # noqa: E402  (hif_sensor/real_data_test.py: reading helpers, SEED, N_TESTS)

SPC = rdt.SPC                     # 2048 samples per cycle, the rate the fusion waveforms use
SEG_CYCLES = 48                   # covers the longest post-fault span of a fusion record (64 - 4 - 12 cycles)
OUT = ROOT / "archive" / "generated" / "vehif_arc_bank.npz"   # config.GENERATED


def segment(g) -> tuple[np.ndarray, float]:
    spc = rdt.samples_per_cycle(rdt.read_head(g["voltage_lf"], 1 << 18)) if "voltage_lf" in g else 2000.0
    raw, _ = rdt.read_tail(g["current_lf"], int(rdt.MAX_SECONDS * rdt.GRID_HZ * spc))
    raw = np.nan_to_num(raw)
    x = rdt.to_sensor_rate(raw - raw.mean(), spc)
    n = len(x) // SPC * SPC
    if n < SEG_CYCLES * SPC:
        raise ValueError("recording shorter than the segment")
    x = x[:n]
    ms = rdt.cycle_ms(x)
    r20 = rdt.rolling_rms(ms, 20)
    c_peak = int(np.argmax(r20)) + 10                       # centre of the strongest 20-cycle window
    c0 = int(np.clip(c_peak - SEG_CYCLES // 2, 0, len(ms) - SEG_CYCLES))
    seg = x[c0 * SPC:(c0 + SEG_CYCLES) * SPC]
    rms = float(np.sqrt(np.mean(seg ** 2)))
    if rms <= 1e-9:
        raise ValueError("no current in the segment")
    return (seg / rms).astype(np.float32), float(r20.max())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", default=None, help="path to hif_vegetation_dataset.h5 (default: search /kaggle/input)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    path = args.h5 or rdt.find_h5()
    if not path:
        raise SystemExit("VeHIF file not found: attach the Kaggle dataset or pass --h5")
    t0 = time.time()
    with h5py.File(path, "r") as f:
        tg = f[next(k for k in f.keys() if k.lower().startswith("test"))]
        ids = sorted(tg.keys())
        valid = [i for i in ids if (rdt.attr(tg[i], "report_validity") or "valid").lower() != "invalid"]
        order = np.random.default_rng(rdt.SEED).permutation(len(valid))
        chosen = sorted(valid[k] for k in (order[:rdt.N_TESTS] if rdt.N_TESTS else order))
        arcs, kept, peaks, skipped = [], [], [], []
        for rid in chosen:
            try:
                seg, peak = segment(tg[rid])
            except (ValueError, KeyError) as e:
                skipped.append([rid, str(e)])
                continue
            arcs.append(seg)
            kept.append(rid)
            peaks.append(peak)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, arcs=np.stack(arcs), ids=np.array(kept), peak_rms20_A=np.array(peaks),
                        samples_per_cycle=np.int64(SPC), segment_cycles=np.int64(SEG_CYCLES))
    print(f"{len(kept)} of {len(chosen)} recordings kept ({len(skipped)} skipped), "
          f"median peak 20-cycle RMS {np.median(peaks):.2f} A, {time.time() - t0:.0f} s -> {args.out}")
    for rid, why in skipped[:10]:
        print("  skipped", rid, why)


if __name__ == "__main__":
    main()
