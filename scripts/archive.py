"""Local run archive: every output a run produced, kept in one place so nothing has to be re-run.

    archive/                      (on this machine only, not in git: large files)
      generated/                  intermediate datasets (config.GENERATED): fault sweeps, graph samples, model probabilities
      models/                     trained models (config.MODELS)
      kaggle/<kernel>/            outputs pulled from each Kaggle kernel, with _download.json (status, time, SHA-256)
      kaggle/_earlier_downloads/  outputs pulled by hand before this archive existed (copied from dist/)
      INDEX.md, index.json        what each run is, where it ran, which files it wrote, and their SHA-256

results/ stays the source of truth for every published number; its run records (results/provenance/,
hif_sensor/results/provenance/) are listed here, never rewritten.

    python scripts/archive.py pull             # pull the outputs of every project kernel on Kaggle
    python scripts/archive.py pull --kernel shf-hourly-restoration
    python scripts/archive.py index            # rebuild archive/INDEX.md and archive/index.json

Nothing here re-runs a study. `pull` only downloads what Kaggle already holds.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shf import config  # noqa: E402

ARCHIVE = config.ARCHIVE
KAGGLE_DIR = ARCHIVE / "kaggle"
OWNER = "christoopherchau"

# Every Kaggle kernel of this project: slug -> what it ran (from notebooks/ and dist/*/kernel-metadata.json).
KERNELS = {
    "self-healing-feeder-run": "Main study: fault sweep, FPI + ML, restoration (notebooks/kaggle_run.ipynb)",
    "shf-hourly-restoration": "Hourly restoration over a year of PJM AEP load (notebooks/kaggle_hourly.ipynb)",
    "self-healing-feeder-active-grid-gnn": "Active-grid GNN + conformal on IEEE 123/34 (notebooks/kaggle_active_grid.ipynb)",
    "self-healing-feeder-active-hard34": "Active grid, hard IEEE 34 variant (notebooks/kaggle_active_hard34.ipynb)",
    "self-healing-feeder-active-ieee37": "Active grid on IEEE 37 (notebooks/kaggle_active_ieee37.ipynb)",
    "self-healing-feeder-bench-g1": "Multi-feeder zero-shot benchmark, group 1",
    "self-healing-feeder-bench-g2": "Multi-feeder zero-shot benchmark, group 2",
    "self-healing-feeder-bench-g3": "Multi-feeder zero-shot benchmark, group 3",
    "self-healing-feeder-hif-fusion": "Two-tier HIF fusion v1 (notebooks/kaggle_hif_fusion.ipynb)",
    "shf-hif-fusion-realistic-t66-gpu": "Two-tier HIF fusion, realistic v2 (notebooks/kaggle_hif_fusion_realistic.ipynb)",
    "shf-hif-fusion-vehif-gpu": "HIF fusion with real VeHIF arc shapes, study #12 (notebooks/kaggle_hif_fusion_vehif.ipynb)",
    "hif-sensor-phase-1-5-vehif-adaptation": "Tier-1 HIF sensor Phase 1.5 few-shot VeHIF adaptation (hif_sensor/)",
}


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def kaggle_cli() -> str:
    exe = Path(sys.executable).parent / ("kaggle.exe" if sys.platform == "win32" else "kaggle")
    return str(exe) if exe.exists() else (shutil.which("kaggle") or "kaggle")


def run_cli(args: list[str], timeout: int) -> tuple[int, str]:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}   # file names with Ω crash a cp1252 console
    r = subprocess.run([kaggle_cli(), *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout, env=env)
    out = "\n".join(l for l in (r.stdout + r.stderr).splitlines() if "outdated" not in l.lower())
    return r.returncode, out.strip()


def files_of(d: Path, skip: set[str] = frozenset()) -> list[dict]:
    out = []
    for p in sorted(d.rglob("*")):
        if p.is_file() and p.name not in skip:
            out.append({"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)})
    return out


def pull(slugs: list[str]) -> None:
    KAGGLE_DIR.mkdir(parents=True, exist_ok=True)
    for slug in slugs:
        kid = f"{OWNER}/{slug}"
        dest = KAGGLE_DIR / slug
        dest.mkdir(parents=True, exist_ok=True)
        code, status = run_cli(["kernels", "status", kid], 90)
        state = status.split("has status")[-1].strip().strip('"') if "has status" in status else status
        print(f"{slug}: {state}", flush=True)
        code_o, out = run_cli(["kernels", "output", kid, "-p", str(dest), "-o"], 1800)
        rec = {
            "kernel": kid,
            "what": KERNELS.get(slug, ""),
            "status_at_pull": state,
            "pulled_utc": now(),
            "pull_exit_code": code_o,
            "pull_message": out[-800:],
            "files": files_of(dest, {"_download.json"}),
        }
        (dest / "_download.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(f"  {len(rec['files'])} files, {sum(f['bytes'] for f in rec['files']) / 1e6:.1f} MB, exit {code_o}", flush=True)


def provenance_records() -> list[dict]:
    recs = []
    for base in (ROOT / "results" / "provenance", ROOT / "hif_sensor" / "results" / "provenance"):
        for p in sorted(base.glob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception as e:  # noqa: BLE001
                recs.append({"record": p.relative_to(ROOT).as_posix(), "error": str(e)})
                continue
            files = d.get("files") or {}
            recs.append({
                "record": p.relative_to(ROOT).as_posix(),
                "producer": d.get("producer", p.stem),
                "command": d.get("command"),
                "written_utc": d.get("written_utc"),
                "git_commit": d.get("git_commit"),
                "n_files": len(files) if isinstance(files, (dict, list)) else None,
                "files": sorted(files) if isinstance(files, dict) else files,
            })
    return recs


def index() -> None:
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    kaggle = []
    if KAGGLE_DIR.exists():
        for d in sorted(p for p in KAGGLE_DIR.iterdir() if p.is_dir()):
            meta = d / "_download.json"
            rec = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {"kernel": None, "what": "copied by hand"}
            rec["folder"] = d.relative_to(ROOT).as_posix()
            rec["files"] = files_of(d, {"_download.json"})
            kaggle.append(rec)
    local = {name: files_of(path) if path.exists() else [] for name, path in
             (("generated", config.GENERATED), ("models", config.MODELS))}
    data = {"built_utc": now(), "archive": ARCHIVE.relative_to(ROOT).as_posix(), "kaggle": kaggle,
            "local": local, "run_records": provenance_records()}
    (ARCHIVE / "index.json").write_text(json.dumps(data, indent=1), encoding="utf-8")

    mb = lambda fs: sum(f["bytes"] for f in fs) / 1e6  # noqa: E731
    L = ["# Run archive", "",
         f"Built {data['built_utc']} by `python scripts/archive.py index`. On this machine only (not in git).",
         "Every published number still comes from `results/`; this folder keeps the inputs and raw outputs",
         "behind those numbers so a study can be re-scored or re-plotted without re-running it.", "",
         "## Kaggle kernels", "",
         "| Folder | Kernel | What it ran | Status when pulled | Pulled (UTC) | Files | MB |",
         "|---|---|---|---|---|---:|---:|"]
    for k in kaggle:
        L.append(f"| `{k['folder']}` | {k.get('kernel') or '—'} | {k.get('what', '')} | {k.get('status_at_pull', '—')} | "
                 f"{k.get('pulled_utc', '—')} | {len(k['files'])} | {mb(k['files']):.1f} |")
    L += ["", "## Local working data", "", "| Folder | What | Files | MB |", "|---|---|---:|---:|",
          f"| `{config.GENERATED.relative_to(ROOT).as_posix()}` | intermediate datasets and model probabilities "
          f"(re-used by scripts that take `--skip-sweep` / read `config.GENERATED`) | {len(local['generated'])} | {mb(local['generated']):.1f} |",
          f"| `{config.MODELS.relative_to(ROOT).as_posix()}` | trained models (`model.pkl`, `transfer/`) | "
          f"{len(local['models'])} | {mb(local['models']):.1f} |", "",
          "## Run records behind `results/`", "",
          "| Record | Producer | Written (UTC) | Git commit | Files |", "|---|---|---|---|---:|"]
    for r in data["run_records"]:
        L.append(f"| `{r['record']}` | {r.get('producer', '')} | {r.get('written_utc') or '—'} | "
                 f"{(r.get('git_commit') or '—')[:10]} | {r.get('n_files') if r.get('n_files') is not None else '—'} |")
    L += ["", "Per-file SHA-256 for everything above is in `index.json`.", ""]
    (ARCHIVE / "INDEX.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {ARCHIVE / 'INDEX.md'} ({len(kaggle)} Kaggle folders, {len(data['run_records'])} run records)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pull", help="download Kaggle kernel outputs into archive/kaggle/")
    p.add_argument("--kernel", action="append", help="kernel slug (repeatable); default: all project kernels")
    sub.add_parser("index", help="rebuild archive/INDEX.md and archive/index.json")
    a = ap.parse_args()
    if a.cmd == "pull":
        pull(a.kernel or list(KERNELS))
        index()
    else:
        index()


if __name__ == "__main__":
    main()
