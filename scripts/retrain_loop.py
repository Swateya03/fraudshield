"""
scripts/retrain_loop.py
────────────────────────
Drift-triggered champion/challenger retraining loop.

Steps:
  1. Check feature drift (PSI across all monitored features)
  2. If RETRAIN_REQUIRED (or --force): train a challenger model
  3. Score champion and challenger on the same current rows (users neither model was fitted on)
  4. Promote challenger if that same-rows AUC gap is within tolerance; record both scores and the row count
  5. Write JSON result file for CI job summary

Exit codes:
  0 — completed (whether or not retraining happened)
  1 — fatal error during setup or training

Usage:
  python scripts/retrain_loop.py
  python scripts/retrain_loop.py --force true
  python scripts/retrain_loop.py --force true --output result.json
"""

import argparse
import json
import sys
from datetime import datetime
from typing import Optional, Tuple

from rich.console import Console

from fraudshield_core.config import config
from ml_pipeline.monitoring.drift import run_drift_report
from ml_pipeline.training.registry import LocalFileRegistry
from ml_pipeline.training.compare import same_rows_comparison, ComparisonUnavailable
from fraudshield_core.models import ModelMetadata

console = Console()

# Challenger must not be more than this much worse than champion to be promoted.
# A negative delta means challenger can be slightly below champion and still win
# (guards against noise in small test sets flipping a good model).
MIN_AUC_IMPROVEMENT = -0.005


def _load_champion(registry: LocalFileRegistry) -> Tuple[Optional[str], float]:
    """Returns (version, auc_roc) for the current champion, or (None, 0.0)."""
    try:
        _, meta = registry.load("current")
        return meta.version, meta.auc_roc
    except FileNotFoundError:
        return None, 0.0


def _train_challenger():
    """Train on the current data. Returns (model, metadata, X, y, groups) so the same data can be
    used for the same-rows comparison."""
    from ml_pipeline.training.dataset import build_training_dataset
    from ml_pipeline.training.train import train

    X, y, groups = build_training_dataset()
    model, metadata = train(X, y, groups=groups)
    return model, metadata, X, y, groups


def main() -> None:
    parser = argparse.ArgumentParser(description="Drift-triggered retrain loop")
    parser.add_argument(
        "--force",
        type=lambda v: v.lower() == "true",
        default=False,
        help="Retrain even if no drift is detected (for manual / CI override)",
    )
    parser.add_argument(
        "--output",
        default="retrain_result.json",
        help="Path to write the JSON result file",
    )
    args = parser.parse_args()

    result = {
        "run_at": datetime.utcnow().isoformat(),
        "recommendation": "STABLE",
        "max_psi": 0.0,
        "retrain_triggered": False,
        "champion_version": None,
        "champion_auc": None,
        "challenger_version": None,
        "challenger_auc": None,
        "saved_auc_delta": None,            # saved AUCs come from different rows: reported, not used
        "champion_auc_same_rows": None,
        "challenger_auc_same_rows": None,
        "same_rows_delta": None,            # the promotion decision uses this
        "same_rows_n_rows": None,
        "same_rows_n_users": None,
        "same_rows_n_positive": None,
        "promoted": False,
        "promotion_reason": None,
    }

    # ── Step 1: Drift check ───────────────────────────────────────────────────
    console.print("\n[bold cyan]FraudShield — Retrain Loop[/bold cyan]\n")
    console.print("[bold]Step 1/3  Running drift check...[/bold]")

    report = run_drift_report(baseline_days=60, current_days=7)

    if "error" in report:
        console.print(f"[yellow]  Drift check inconclusive: {report['error']}[/yellow]")
        result["recommendation"] = "SKIPPED"
    else:
        result["max_psi"] = report["max_psi"]
        result["recommendation"] = report["recommendation"]
        console.print(
            f"  Max PSI: [bold]{report['max_psi']:.4f}[/bold]  →  "
            f"[{'red' if report['recommendation'] == 'RETRAIN_REQUIRED' else 'yellow' if report['recommendation'] == 'MONITOR' else 'green'}]"
            f"{report['recommendation']}[/]"
        )

    should_retrain = args.force or result["recommendation"] == "RETRAIN_REQUIRED"

    if not should_retrain:
        console.print(
            f"\n[green]No retraining needed. "
            f"{'Drift within safe range.' if result['recommendation'] == 'MONITOR' else 'Model stable.'}[/green]\n"
        )
        _write_result(result, args.output)
        return

    if args.force and result["recommendation"] != "RETRAIN_REQUIRED":
        console.print("[yellow]  --force flag set: retraining regardless of drift status[/yellow]")

    # ── Step 2: Load champion baseline ───────────────────────────────────────
    console.print(f"\n[bold]Step 2/3  Loading champion...[/bold]")
    registry = LocalFileRegistry()
    champion_version, champion_auc = _load_champion(registry)

    result["champion_version"] = champion_version
    result["champion_auc"] = champion_auc
    result["retrain_triggered"] = True

    if champion_version:
        console.print(f"  Champion: [cyan]{champion_version}[/cyan]  AUC {champion_auc:.4f}")
    else:
        console.print("  [yellow]No champion found — first trained model will be auto-promoted[/yellow]")

    # ── Step 3: Train challenger ──────────────────────────────────────────────
    console.print(f"\n[bold]Step 3/3  Training challenger...[/bold]")

    try:
        model, metadata, X, y, groups = _train_challenger()
    except Exception as exc:
        console.print(f"[red]  Training failed: {exc}[/red]")
        result["promotion_reason"] = f"training_error: {exc}"
        _write_result(result, args.output)
        sys.exit(1)

    result["challenger_version"] = metadata.version
    result["challenger_auc"] = metadata.auc_roc
    console.print(f"  Challenger: [cyan]{metadata.version}[/cyan]  AUC {metadata.auc_roc:.4f}")

    # ── Promotion decision ────────────────────────────────────────────────────
    registry.save(model, metadata)

    if champion_version is None:
        # No champion exists yet — always promote the first trained model
        registry.promote(metadata.version)
        result["promoted"] = True
        result["promotion_reason"] = "first_model"
        console.print(f"\n[bold green][ok] {metadata.version} promoted (first model in registry)[/bold green]")

    else:
        result["saved_auc_delta"] = round(metadata.auc_roc - champion_auc, 4)
        try:
            champion_model, _ = registry.load(champion_version)
            comp = same_rows_comparison(
                champion_model, champion_version, registry.load_fit_users(champion_version),
                model, metadata.version, set(metadata.fit_users or []) or None,
                X, y, groups)
        except ComparisonUnavailable as exc:
            result["promotion_reason"] = f"no_fair_comparison: {exc}"
            console.print(f"\n[yellow]No same-rows comparison ({exc}). Champion "
                          f"[cyan]{champion_version}[/cyan] retained.[/yellow]")
            _write_result(result, args.output)
            return
        registry.save_comparison(comp)
        delta = comp["delta"]
        result.update(champion_auc_same_rows=comp["champion_auc_same_rows"],
                      challenger_auc_same_rows=comp["challenger_auc_same_rows"],
                      same_rows_delta=delta, same_rows_n_rows=comp["n_rows"],
                      same_rows_n_users=comp["n_users"], same_rows_n_positive=comp["n_positive"])
        console.print(f"  Same rows ({comp['n_rows']:,} rows, {comp['n_users']:,} users): champion "
                      f"{comp['champion_auc_same_rows']:.4f}, challenger {comp['challenger_auc_same_rows']:.4f}"
                      f"  (saved AUCs differ by {result['saved_auc_delta']:+.4f}; not used)")
        if delta >= MIN_AUC_IMPROVEMENT:
            registry.promote(metadata.version)
            result["promoted"] = True
            result["promotion_reason"] = f"same_rows_auc_delta={delta:+.4f}"
            console.print(
                f"\n[bold green]✓ {metadata.version} promoted "
                f"(same-rows Δ AUC {delta:+.4f} vs champion {champion_version})[/bold green]"
            )
        else:
            result["promotion_reason"] = f"challenger_lost same_rows_auc_delta={delta:+.4f}"
            console.print(
                f"\n[yellow]Challenger did not improve on the same rows "
                f"(Δ AUC {delta:+.4f}). Champion [cyan]{champion_version}[/cyan] retained.[/yellow]"
            )

    _write_result(result, args.output)


def _write_result(result: dict, path: str) -> None:
    # The champion as of the end of this run, retrained or not: the rollback workflow checks that it is
    # health-checking exactly this version.
    try:
        result["current_champion"] = LocalFileRegistry().get_champion_version()
    except Exception:
        result["current_champion"] = None
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    console.print(f"\n  Result written -> [dim]{path}[/dim]\n")


if __name__ == "__main__":
    main()
