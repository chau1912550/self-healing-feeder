"""Local run archive: every output a run produced, kept in one place so nothing has to be re-run.

    archive/                      (on this machine only, not in git: large files)
      generated/                  intermediate datasets (config.GENERATED): fault sweeps, graph samples, model probabilities
      models/                     trained models (config.MODELS)
      kaggle/<kernel>/pull-<UTC>/ outputs of one pull of a Kaggle kernel, with _download.json (status, time, SHA-256);
                                  every pull gets its own folder and is never overwritten (owner, 2026-11-30)
      kaggle/<kernel>/            pulls made before 2026-11-30 sit directly here (one pull each)
      kaggle/_earlier_downloads/  outputs pulled by hand before this archive existed (copied from dist/)
      INDEX.md, index.json        what each run is, where it ran, which files it wrote, and their SHA-256

    harness/kaggle_runs.json      (in git, append-only) one entry per pull: kernel, what it ran, when, folder, files,
                                  SHA-256 of the file list, and the run records its outputs feed. NUMBERS.md section 9
                                  is written from it, so a session on any account sees what Kaggle data exists.

results/ stays the source of truth for every published number; its run records (results/provenance/,
hif_sensor/results/provenance/) are listed here, never rewritten.

    python scripts/archive.py pull             # pull the outputs of every project kernel on Kaggle
    python scripts/archive.py pull --kernel shf-hourly-restoration
    python scripts/archive.py register         # add pulls already on disk that harness/kaggle_runs.json lacks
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

REGISTRY = ROOT / "harness" / "kaggle_runs.json"

# Every Kaggle kernel of this project: slug -> (what it ran, run records in results/provenance/ its outputs fed).
# A new kernel is added here before its first pull.
KERNELS = {
    "self-healing-feeder-run": ("Main study: fault sweep, FPI + ML, restoration (notebooks/kaggle_run.ipynb)", ["run"]),
    "shf-hourly-restoration": ("Hourly restoration over a year of PJM AEP load (notebooks/kaggle_hourly.ipynb)",
                               ["load_shape", "hourly_restoration"]),
    "self-healing-feeder-active-grid-gnn": ("Active-grid GNN + conformal on IEEE 123/34 (notebooks/kaggle_active_grid.ipynb)",
                                            ["active_grid", "active_conformal_posthoc"]),
    "self-healing-feeder-active-hard34": ("Active grid, hard IEEE 34 variant (notebooks/kaggle_active_hard34.ipynb)", []),
    "self-healing-feeder-active-ieee37": ("Active grid on IEEE 37 (notebooks/kaggle_active_ieee37.ipynb)",
                                          ["active_grid_ieee37", "active_conformal_posthoc_ieee37"]),
    "self-healing-feeder-bench-g1": ("Multi-feeder zero-shot benchmark, group 1", ["transfer_multi_feeder_benchmark"]),
    "self-healing-feeder-bench-g2": ("Multi-feeder zero-shot benchmark, group 2", ["transfer_multi_feeder_benchmark"]),
    "self-healing-feeder-bench-g3": ("Multi-feeder zero-shot benchmark, group 3", ["transfer_multi_feeder_benchmark"]),
    "self-healing-feeder-hif-fusion": ("Two-tier HIF fusion v1 (notebooks/kaggle_hif_fusion.ipynb)", ["hif_fusion"]),
    "shf-hif-fusion-realistic-t66-gpu": ("Two-tier HIF fusion, realistic v2 (notebooks/kaggle_hif_fusion_realistic.ipynb)",
                                         ["hif_fusion_realistic"]),
    "shf-hif-fusion-vehif-gpu": ("HIF fusion with real VeHIF arc shapes, study #12 (notebooks/kaggle_hif_fusion_vehif.ipynb)",
                                 ["hif_fusion_vehif"]),
    "hif-sensor-phase-1-5-vehif-adaptation": ("Tier-1 HIF sensor Phase 1.5 few-shot VeHIF adaptation (hif_sensor/)", []),
    "shf-hif-fusion-feeders-g1": ("Edge HIF sensor on 11 feeders, group 1: ckt7, ckt24, ieee34, ieee13 "
                                  "(notebooks/kaggle_hif_fusion_feeders.ipynb)", ["hif_fusion_feeders"]),
    "shf-hif-fusion-feeders-g2": ("Edge HIF sensor on 11 feeders, group 2: ieee8500, j1, m1", ["hif_fusion_feeders"]),
    "shf-hif-fusion-feeders-g3": ("Edge HIF sensor on 11 feeders, group 3: eu_lv, ieee37, k1, ckt5", ["hif_fusion_feeders"]),
    "shf-hif-fusion-stability-g1": ("Stability check of the 11-feeder HIF result, 10 bus splits, group 1: ckt7, ieee13, "
                                    "m1, j1 (notebooks/kaggle_hif_fusion_stability.ipynb)", ["hif_fusion_stability"]),
    "shf-hif-fusion-stability-g2": ("Stability check, group 2: eu_lv, ieee37, ckt24", ["hif_fusion_stability"]),
    "shf-hif-fusion-stability-g3": ("Stability check, group 3: k1, ieee8500, ckt5, ieee34", ["hif_fusion_stability"]),
}


def registry() -> list[dict]:
    return json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else []


def add_to_registry(entry: dict) -> None:
    """Append one pull. Entries are never edited or removed (harness/check.py checks against git HEAD)."""
    runs = registry()
    if any(r["folder"] == entry["folder"] for r in runs):
        return
    runs.append(entry)
    REGISTRY.write_text(json.dumps(runs, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def registry_entry(rec: dict, folder: Path) -> dict:
    slug = rec["kernel"].split("/")[-1] if rec.get("kernel") else folder.name
    files = rec.get("files", [])
    listing = "\n".join(f"{f['path'].split(folder.relative_to(ROOT).as_posix() + '/')[-1]} {f['sha256']}" for f in files)
    return {"kernel": rec.get("kernel"), "what": rec.get("what") or KERNELS.get(slug, ("", []))[0],
            "feeds_run_records": KERNELS.get(slug, ("", []))[1], "status_at_pull": rec.get("status_at_pull"),
            "pulled_utc": rec.get("pulled_utc"), "folder": folder.relative_to(ROOT).as_posix(),
            "files": len(files), "bytes": sum(f["bytes"] for f in files),
            "files_sha256": hashlib.sha256(listing.encode("utf-8")).hexdigest()}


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
    """Files under d, except names in skip and anything inside a later pull-<UTC> subfolder of d."""
    out = []
    for p in sorted(d.rglob("*")):
        if any(part.startswith("pull-") for part in p.relative_to(d).parts[:-1]):
            continue
        if p.is_file() and p.name not in skip:
            out.append({"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)})
    return out


def pull(slugs: list[str]) -> None:
    KAGGLE_DIR.mkdir(parents=True, exist_ok=True)
    for slug in slugs:
        kid = f"{OWNER}/{slug}"
        code, status = run_cli(["kernels", "status", kid], 90)
        state = status.split("has status")[-1].strip().strip('"') if "has status" in status else status
        print(f"{slug}: {state}", flush=True)
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%SZ")
        dest = KAGGLE_DIR / slug / f"pull-{stamp}"            # its own folder: an earlier pull is never overwritten
        if dest.exists():
            raise SystemExit(f"{dest} exists; refusing to overwrite an earlier pull")
        dest.mkdir(parents=True)
        code_o, out = run_cli(["kernels", "output", kid, "-p", str(dest)], 1800)
        rec = {
            "kernel": kid,
            "what": KERNELS.get(slug, ("", []))[0],
            "status_at_pull": state,
            "pulled_utc": now(),
            "pull_exit_code": code_o,
            "pull_message": out[-800:],
            "files": files_of(dest, {"_download.json"}),
        }
        (dest / "_download.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        if code_o == 0 and rec["files"]:
            add_to_registry(registry_entry(rec, dest))
        print(f"  {len(rec['files'])} files, {sum(f['bytes'] for f in rec['files']) / 1e6:.1f} MB, exit {code_o} -> {dest}",
              flush=True)


def pull_folders() -> list[Path]:
    """Every pull on disk: legacy kernel folders (one pull, _download.json at the top) and pull-<UTC> subfolders."""
    out = []
    if KAGGLE_DIR.exists():
        for d in sorted(p for p in KAGGLE_DIR.iterdir() if p.is_dir()):
            if (d / "_download.json").exists():
                out.append(d)
            out += sorted(p for p in d.glob("pull-*") if (p / "_download.json").exists())
    return out


def register() -> None:
    """Add pulls already on disk (for example those made before the registry existed) that the registry lacks."""
    known = {r["folder"] for r in registry()}
    n = 0
    for d in pull_folders():
        if d.relative_to(ROOT).as_posix() in known:
            continue
        rec = json.loads((d / "_download.json").read_text(encoding="utf-8"))
        rec["files"] = files_of(d, {"_download.json"})
        add_to_registry(registry_entry(rec, d))
        n += 1
    print(f"{REGISTRY.relative_to(ROOT)}: {n} pull(s) added, {len(registry())} in all")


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
        pulls = set(pull_folders())
        hand = [p for p in KAGGLE_DIR.iterdir() if p.is_dir() and p not in pulls and not any(p.glob("pull-*"))]
        for d in sorted(pulls | set(hand)):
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
    sub.add_parser("register", help="add pulls already on disk to harness/kaggle_runs.json")
    sub.add_parser("index", help="rebuild archive/INDEX.md and archive/index.json")
    a = ap.parse_args()
    if a.cmd == "pull":
        pull(a.kernel or list(KERNELS))
        index()
    elif a.cmd == "register":
        register()
    else:
        index()


if __name__ == "__main__":
    main()
