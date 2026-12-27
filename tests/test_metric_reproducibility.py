"""
The same seed and anchor must give identical verified metrics whatever the wall clock says.

Each run happens in its own subprocess with its own temporary database, registry, MLflow store and
dataset metadata, and with datetime.utcnow()/now() replaced by a fixed fake clock before any project
module is imported. Two runs use the same seed and anchor under clocks about ten weeks apart; their
metrics must match exactly. A small dataset (300 users, 30 days) keeps this to well under a minute.
"""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RUNNER = textwrap.dedent('''
    import datetime as _dt, json, sys
    # Heavy libraries first, with the real datetime class, so their type checks are unaffected.
    import numpy, pandas, sqlalchemy, sklearn, xgboost  # noqa: F401

    FAKE = _dt.datetime.fromisoformat(sys.argv[1])

    class FakeDateTime(_dt.datetime):
        @classmethod
        def utcnow(cls):
            return cls.fromisoformat(FAKE.isoformat())

        @classmethod
        def now(cls, tz=None):
            t = cls.fromisoformat(FAKE.isoformat())
            return t if tz is None else t.replace(tzinfo=_dt.timezone.utc).astimezone(tz)

    _dt.datetime = FakeDateTime   # project modules import datetime after this line

    sys.path.insert(0, sys.argv[4])   # scripts/ of the repo; cwd is the temp folder
    import seed_data, verify_metrics
    seed_data.seed(base_seed=int(sys.argv[2]), anchor=_dt.datetime.fromisoformat(sys.argv[3]),
                   n_users=300, n_days=30)
    print("RESULT " + json.dumps(verify_metrics.compute_metrics(), sort_keys=True))
''')

def _run(tmp_path: Path, name: str, clock: str, seed: int, anchor: str) -> dict:
    d = tmp_path / name
    d.mkdir()
    env = dict(
        os.environ,
        DB_URL=f"sqlite:///{(d / 'fraud.db').as_posix()}",
        MODEL_REGISTRY_PATH=str(d / "registry"),
        MLFLOW_TRACKING_URI=f"sqlite:///{(d / 'mlflow.db').as_posix()}",
        DATASET_METADATA_PATH=str(d / "dataset_metadata.json"),
        MLFLOW_DISABLE_TELEMETRY="true",
        APP_ENV="development",
        PYTHONPATH=str(ROOT),
        PYTHONHASHSEED="0",
    )
    # cwd is the run's temp folder: MLflow writes its artifacts to ./mlruns there, not into the repo.
    r = subprocess.run([sys.executable, "-c", RUNNER, clock, str(seed), anchor, str(ROOT / "scripts")],
                       cwd=d, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    line = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")][-1]
    return json.loads(line[len("RESULT "):])

def test_same_seed_and_anchor_give_identical_metrics_on_different_days(tmp_path):
    anchor = "2026-12-27T00:00:00"
    early = _run(tmp_path, "early", "2027-01-03T09:15:00", seed=3, anchor=anchor)
    late = _run(tmp_path, "late", "2027-03-15T21:40:00", seed=3, anchor=anchor)
    assert early == late
    assert not (ROOT / "mlruns").exists(), "the test wrote MLflow artifacts into the repo"
