"""
scripts/compare_models.py
─────────────────────────
Score two registry versions on the same current rows (users neither was fitted on) and record the
result, so A/B auto-promotion can use it:

    python scripts/compare_models.py --champion v20261227_1530 --challenger v20261227_1612

Prints the comparison; exits 1 if no fair comparison is possible.
"""
import argparse
import json
import sys

from ml_pipeline.training.compare import ComparisonUnavailable, same_rows_comparison
from ml_pipeline.training.dataset import build_training_dataset
from ml_pipeline.training.registry import LocalFileRegistry


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--champion", required=True)
    ap.add_argument("--challenger", required=True)
    args = ap.parse_args()
    reg = LocalFileRegistry()
    champ, _ = reg.load(args.champion)
    chal, _ = reg.load(args.challenger)
    X, y, groups = build_training_dataset()
    try:
        comp = same_rows_comparison(champ, args.champion, reg.load_fit_users(args.champion),
                                    chal, args.challenger, reg.load_fit_users(args.challenger), X, y, groups)
    except ComparisonUnavailable as exc:
        print(f"No fair comparison: {exc}")
        return 1
    path = reg.save_comparison(comp)
    print(json.dumps(comp, indent=2))
    print(f"recorded: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
