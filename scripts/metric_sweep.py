"""
scripts/metric_sweep.py
───────────────────────
Runs seed_data.py --seed S --anchor-time A → train_model.py → verify_metrics.py once per seed and reports, for every
metric the README quotes, the median and the full range (min–max) over the runs.

    python scripts/metric_sweep.py --seeds 1-10 --out sweep_results/

Each run gets its own temporary database, model registry and MLflow store, so local_store/fraud.db and
your development models are not touched.
Per-seed JSON from verify_metrics.py and a summary.json/summary.md are written to --out.
All numbers are on synthetic data.
"""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (section, README label, results key, metric key, scale, decimals)
README_METRICS = [
    ("Supervised champion", "AUC-ROC", "supervised_own_test", "auc_roc", 1, 3),
    ("Supervised champion", "AUC-PR", "supervised_own_test", "auc_pr", 1, 3),
    ("Supervised champion", "Precision @ BLOCK (0.85)", "supervised_own_test", "precision@block", 1, 2),
    ("Supervised champion", "Recall @ BLOCK (0.85)", "supervised_own_test", "recall@block", 1, 2),
    ("Supervised champion", "False-positive rate @ BLOCK (%)", "supervised_own_test", "fpr@block", 100, 1),
    ("Supervised champion", "Precision @ REVIEW (0.50)", "supervised_own_test", "precision@review", 1, 2),
    ("Supervised champion", "Recall @ REVIEW (0.50)", "supervised_own_test", "recall@review", 1, 2),
    ("Same test users", "Supervised AUC-ROC", "supervised_common_test", "auc_roc", 1, 3),
    ("Same test users", "PU AUC-ROC", "pu_common_test", "auc_roc", 1, 3),
    ("Same test users", "Supervised AUC-PR", "supervised_common_test", "auc_pr", 1, 3),
    ("Same test users", "PU AUC-PR", "pu_common_test", "auc_pr", 1, 3),
    ("Same test users", "Supervised highest score", "supervised_common_test", "max_score", 1, 2),
    ("Same test users", "PU highest score", "pu_common_test", "max_score", 1, 2),
]


def parse_seeds(text):
    seeds = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds


def run(cmd, env, log, cwd):
    with open(log, "a") as fh:
        fh.write(f"\n$ {' '.join(cmd)}\n")
        fh.flush()
        r = subprocess.run(cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)} failed (exit {r.returncode}); see {log}")


def one_seed(seed, out_dir, anchor):
    tmp = Path(tempfile.mkdtemp(prefix=f"fs-sweep-{seed}-"))
    (tmp / "registry").mkdir()
    env = dict(os.environ,
               DB_URL=f"sqlite:///{(tmp / 'fraud.db').as_posix()}",
               MODEL_REGISTRY_PATH=str(tmp / "registry"),
               MLFLOW_TRACKING_URI=f"sqlite:///{(tmp / 'mlflow.db').as_posix()}",  # works on MLflow 2 and 3
               DATASET_METADATA_PATH=str(tmp / "dataset_metadata.json"),
               MLFLOW_DISABLE_TELEMETRY="true",
               PYTHONHASHSEED="0",
               PYTHONPATH=str(ROOT))  # this checkout, even if another one is pip-installed
    log = out_dir / f"seed_{seed}.log"
    log.write_text("")
    py = sys.executable
    t0 = time.time()
    # Each step runs in the seed's temp folder, so MLflow's ./mlruns artifacts land there, not in the repo.
    scripts = ROOT / "scripts"
    run([py, str(scripts / "seed_data.py"), "--seed", str(seed), "--anchor-time", anchor], env, log, tmp)
    run([py, str(scripts / "train_model.py")], env, log, tmp)
    out = out_dir / f"seed_{seed}.json"
    run([py, str(scripts / "verify_metrics.py"), "--output", str(out)], env, log, tmp)
    res = json.loads(out.read_text())
    res["_run"] = {"seed": seed, "anchor_time": anchor, "seconds": round(time.time() - t0, 1),
                   "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    out.write_text(json.dumps(res, indent=2))
    return res


def summarise(results):
    rows = []
    for section, label, group, key, scale, dec in README_METRICS:
        vals = [r[group][key] * scale for r in results]
        rows.append({"section": section, "metric": label, "n_runs": len(vals),
                     "median": round(statistics.median(vals), dec + 1),
                     "min": round(min(vals), dec + 1), "max": round(max(vals), dec + 1),
                     "values_by_seed": {r["_run"]["seed"]: round(v, 4) for r, v in zip(results, vals)}})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--out", default="sweep_results")
    ap.add_argument("--anchor-time", default=None,
                    help="UTC date-time all runs generate data relative to (default: now, to the hour); recorded")
    args = ap.parse_args()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = parse_seeds(args.seeds)
    anchor = args.anchor_time or datetime.now(timezone.utc).replace(tzinfo=None, minute=0, second=0, microsecond=0).isoformat()
    results = []
    for s in seeds:
        res = one_seed(s, out_dir, anchor)
        print(f"seed {s}: done in {res['_run']['seconds']} s", flush=True)
        results.append(res)
    try:
        import mlflow, sklearn, xgboost  # noqa: E401
        versions = {"mlflow": mlflow.__version__, "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}
    except Exception as exc:  # pragma: no cover
        versions = {"error": str(exc)}
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    summary = {"seeds": seeds, "anchor_time": anchor, "python": platform.python_version(), "packages": versions,
               "commit": commit, "metrics": summarise(results),
               "note": "synthetic data; median and full range over the seeds listed"}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    lines = [f"Seeds {seeds} · anchor {anchor} UTC · Python {summary['python']} · {versions} · commit {commit}", "",
             "| Section | Metric | Median | Range (min – max) |", "|---|---|---|---|"]
    for row in summary["metrics"]:
        lines.append(f"| {row['section']} | {row['metric']} | {row['median']} | {row['min']} – {row['max']} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
