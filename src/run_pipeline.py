"""
End-to-end entry point:  build features -> fit models -> evaluate -> charts.

    python -m src.run_pipeline --mode seed     # fully offline (default)
    python -m src.run_pipeline --mode live     # requires internet; see HOWTO_RUN_LIVE.md
    python -m src.run_pipeline --mode model --dataset path/to/ipo_dataset.csv
        # skip feature building entirely and re-run every model, the
        # evaluation layer and the charts on an existing dataset. Use this
        # after a live run: the ~45-minute FinBERT embedding step never has
        # to be repeated just to re-analyse the same data.

Flags:
    --permutations N   shuffles for the Q2 permutation test (default 199)
    --skip-evaluation  stop after model.py (no permutation test / walk-forward
                       / backtest / charts); fastest possible run
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from . import build_dataset
from . import model as model_mod


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["seed", "live", "model"], default="seed")
    parser.add_argument("--dataset", type=Path, default=None,
                        help="existing ipo_dataset.csv for --mode model")
    parser.add_argument("--permutations", type=int, default=None)
    parser.add_argument("--skip-evaluation", action="store_true")
    args = parser.parse_args(argv)

    if args.mode == "model":
        if args.dataset is None or not args.dataset.exists():
            parser.error("--mode model needs --dataset pointing at an existing ipo_dataset.csv")
        target = model_mod.PROCESSED / "ipo_dataset.csv"
        if args.dataset.resolve() != target.resolve():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.dataset, target)
        deal_csv = build_dataset.RAW / "deal_characteristics.csv"
        if deal_csv.exists():
            import pandas as pd
            corrected = build_dataset.apply_verified_day1_closes(pd.read_csv(target), deal_csv)
            corrected.to_csv(target, index=False)
            n_ver = int((corrected.get("day1_price_source") == "hand_verified").sum())
            print(f"      day-1 closes: {n_ver}/{len(corrected)} taken from hand-verified values "
                  "in deal_characteristics.csv")
        print(f"[1/3] Using existing dataset {args.dataset} (feature building skipped)")
    else:
        print(f"[1/3] Building feature dataset (mode={args.mode}) ...")
        build_dataset.build_dataset(mode=args.mode)

    print("\n[2/3] Fitting models (LOOCV) ...")
    results, pred_table, importances = model_mod.run()
    model_mod.print_report(results, pred_table, importances)
    print("\nSaved: reports/predictions.csv, reports/feature_importance_full_sample.csv")
    print("Saved: data/processed/ipo_dataset.csv")

    if args.skip_evaluation:
        return

    from . import evaluation, figures

    n_perm = args.permutations or evaluation.N_PERMUTATIONS_DEFAULT
    print(f"\n[3/3] Evaluation: permutation test ({n_perm} shuffles), walk-forward, "
          "allocation backtest ...")
    ev = evaluation.run_evaluation(n_permutations=n_perm)
    evaluation.print_evaluation_report(ev)
    watermark = "SEED DATA: ILLUSTRATIVE ONLY" if args.mode == "seed" else None
    paths = figures.make_all(pred_table, ev, model_mod.REPORTS / "figures", watermark=watermark)
    if args.mode == "seed":
        print("\nNOTE: --mode seed numbers are placeholders (see data/seed/README_SEED.md); "
              "charts are watermarked accordingly. Run --mode live, or --mode model on a "
              "live dataset, for real results.")
    print("\nSaved: reports/evaluation.json, reports/walk_forward_predictions.csv")
    for p in paths:
        print(f"Saved: {p.relative_to(model_mod.ROOT)}")


if __name__ == "__main__":
    main()
