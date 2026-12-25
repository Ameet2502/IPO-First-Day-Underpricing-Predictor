"""Command line for the production layer.

    python -m src.production register [--note TEXT]
    python -m src.production status
    python -m src.production set-status --status SHADOW --by NAME --note TEXT [--model ID] [--make-champion]
    python -m src.production predict --deal examples/deal_example.json [--prices 29,30,31] [--dry-run] [--json]
    python -m src.production record-outcome --ticker X --first-trade-date YYYY-MM-DD --final-price P \
        --close-a C --source-a NAME --close-b C --source-b NAME [--resolved-close C --resolution-note TEXT]
    python -m src.production monitor [--no-apply]
    python -m src.production replay --holdout data/holdout/holdout_primary_20.csv
    python -m src.production stress
    python -m src.production forecast --price 22 --lo 18 --hi 20 [--market 0.20]
    python -m src.production add-deal --ticker X --company NAME --date YYYY-MM-DD --price P --lo L --hi H --close C
    python -m src.production export-web
    python -m src.production pilot --deals examples/bank_pilot_template.csv      (a bank's own deals and order book)
    python -m src.production forward-test
    python -m src.production second-test
    python -m src.production forecast-india --issue-price 600 --size-cr 1500 --qib 80 --nii 60 --retail 20 [--gmp 150]
    python -m src.production add-india-listing --company NAME --date YYYY-MM-DD --issue-price P --listing-price L --size-cr C --qib Q --nii N --retail R [--gmp G]
    python -m src.production add-india-listings --rows "NAME,DATE,ISSUE,OPEN,SIZE,QIB,NII,RETAIL,GMP; NAME,..."
    python -m src.production verify-logs
    python -m src.production report

Exit codes: 0 ok, 2 refused (bad input, out of scope, blocked model), 3 broken log.
"""
from __future__ import annotations

import argparse
import json
import sys

from .config import get_paths
from .ledger import Ledger
from .monitor import OutcomeRefused, format_monitor, record_outcome, replay, run_monitor
from .predict import PredictionRefused, format_prediction, predict_deal
from .registry import RegistryError, champion_id, describe, register, set_status
from .report import write_documents


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.production", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register")
    r.add_argument("--note", default="")
    sub.add_parser("status")
    s = sub.add_parser("set-status")
    s.add_argument("--status", required=True)
    s.add_argument("--by", required=True)
    s.add_argument("--note", required=True)
    s.add_argument("--model")
    s.add_argument("--make-champion", action="store_true")
    p = sub.add_parser("predict")
    p.add_argument("--deal", required=True)
    p.add_argument("--prices", help="comma-separated candidate offer prices")
    p.add_argument("--dry-run", action="store_true", help="do not write to the prediction log")
    p.add_argument("--json", action="store_true")
    o = sub.add_parser("record-outcome")
    for a in ("--ticker", "--first-trade-date", "--source-a", "--source-b"):
        o.add_argument(a, required=True)
    for a in ("--final-price", "--close-a", "--close-b"):
        o.add_argument(a, required=True, type=float)
    o.add_argument("--resolved-close", type=float)
    o.add_argument("--resolution-note", default="")
    mo = sub.add_parser("monitor")
    mo.add_argument("--no-apply", action="store_true", help="report only; do not change the model status")
    rp = sub.add_parser("replay")
    rp.add_argument("--holdout", required=True)
    sub.add_parser("verify-logs")
    sub.add_parser("report")
    sub.add_parser("stress")
    sub.add_parser("export-web")
    sub.add_parser("forward-test")
    sub.add_parser("second-test")
    al, fi = sub.add_parser("add-india-listing"), sub.add_parser("forecast-india")
    for a in ("--company", "--date"):
        al.add_argument(a, required=True)
    al.add_argument("--listing-price", type=float, required=True)
    for p_ in (al, fi):
        for a in ("--issue-price", "--size-cr", "--qib", "--nii", "--retail"):
            p_.add_argument(a, type=float, required=True)
        p_.add_argument("--gmp", type=lambda v: float(v) if v else None, help="grey-market premium in rupees, the day before listing")
    sub.add_parser("add-india-listings").add_argument("--rows", required=True)
    sub.add_parser("pilot").add_argument("--deals", required=True)
    fc = sub.add_parser("forecast")
    ad = sub.add_parser("add-deal")
    for a in ("--price", "--lo", "--hi"):
        fc.add_argument(a, type=float, required=True)
        ad.add_argument(a, type=float, required=True)
    fc.add_argument("--market", type=float, help="recent average first-day return, as a fraction")
    ad.add_argument("--close", type=float, required=True)
    ad.add_argument("--close-b", type=float, help="the same close from a second source; must agree within 1%%")
    ad.add_argument("--shares", type=lambda v: float(v) if v else None, help="shares offered, a full count")
    ad.add_argument("--vc", choices=["yes", "no", ""], default="", help="backed by venture capital?")
    sub.add_parser("health")
    for a in ("--ticker", "--company", "--date"):
        ad.add_argument(a, required=True)
    args = ap.parse_args(argv)

    try:
        if args.cmd == "register":
            print(json.dumps(register(note=args.note), indent=2))
        elif args.cmd == "status":
            print(json.dumps(describe(), indent=2))
        elif args.cmd == "set-status":
            print(json.dumps(set_status(args.model or champion_id(), args.status, args.by, args.note,
                                        make_champion=args.make_champion), indent=2))
        elif args.cmd == "predict":
            with open(args.deal, encoding="utf-8") as fh:
                raw = json.load(fh)
            if args.prices:
                raw["candidate_prices"] = [float(x) for x in args.prices.split(",")]
            res = predict_deal(raw, log=not args.dry_run)
            print(json.dumps(res, indent=2) if args.json else format_prediction(res))
        elif args.cmd == "record-outcome":
            print(json.dumps(record_outcome(
                args.ticker, args.first_trade_date, args.final_price, args.close_a, args.source_a,
                args.close_b, args.source_b, args.resolved_close, args.resolution_note), indent=2))
        elif args.cmd == "monitor":
            print(format_monitor(run_monitor(apply=not args.no_apply)))
        elif args.cmd == "replay":
            print(format_monitor(replay(args.holdout)))
        elif args.cmd == "verify-logs":
            paths, bad = get_paths(), False
            for name, path in (("predictions", paths.prediction_log), ("outcomes", paths.outcome_log),
                               ("governance", paths.governance_log)):
                ok, first, n = Ledger(path).verify()
                bad |= not ok
                print(f"{name:12s} {'intact' if ok else 'BROKEN at entry ' + str(first)}  "
                      f"({n} entries, head {Ledger(path).head()[:16]}...)")
            return 3 if bad else 0
        elif args.cmd == "stress":
            from .stress import format_stress, write_stress
            print(format_stress(write_stress()))
        elif args.cmd == "forecast":
            from datetime import date
            from .allyears import market_level, position
            from .online import current_state, forecast
            mk = args.market if args.market is not None else market_level(date.today().year)
            rev = args.price / ((args.lo + args.hi) / 2) - 1
            print(json.dumps({"price_revision": round(rev, 4), **{k: round(v, 4) for k, v in forecast(
                current_state(), rev, position(args.price, args.lo, args.hi), mk).items()}}, indent=2))
        elif args.cmd == "add-deal":
            from .export_web import export
            from .online import add_deal
            print(json.dumps(add_deal(args.ticker, args.company, args.date, args.price, args.lo, args.hi, args.close,
                                      close_b=args.close_b, shares=args.shares, vc={"yes": 1, "no": 0}.get(args.vc)), indent=2))
            print(export())
        elif args.cmd == "second-test":
            from .second_test import run_india, run_us
            print(json.dumps({"us": run_us(), "india": run_india()}, indent=2))
        elif args.cmd == "add-india-listing":
            from .export_web import export
            from .india import add_listing
            print(json.dumps(add_listing(args.company, args.date, args.issue_price, args.listing_price, args.size_cr, args.qib, args.nii, args.retail, args.gmp), indent=2))
            print(export())
        elif args.cmd == "add-india-listings":
            from .export_web import export
            from .india import add_listings
            print(json.dumps(add_listings(args.rows), indent=2))
            print(export())
        elif args.cmd == "forecast-india":
            from datetime import date
            from .india import forecast as india_forecast, state
            print(json.dumps(india_forecast(state()[0], date.today().isoformat(), args.issue_price, args.size_cr, args.qib, args.nii, args.retail, args.gmp), indent=2))
        elif args.cmd == "health":
            from .health import health
            from .online import all_deals, backtest
            h = health(backtest()["forecasts"], str(all_deals()["date"].max()))
            print(json.dumps(h, indent=2))
            return {"ok": 0, "watch": 0, "stand_down": 4}[h["status"]]
        elif args.cmd == "pilot":
            from .bank_pilot import run
            print(json.dumps(run(args.deals), indent=2))
        elif args.cmd == "forward-test":
            from .forward_test import run
            print(json.dumps(run(), indent=2))
        elif args.cmd == "export-web":
            from .export_web import export
            print(export())
        elif args.cmd == "report":
            print(json.dumps(write_documents(), indent=2))
    except PredictionRefused as e:
        print("REFUSED:\n  - " + "\n  - ".join(e.reasons), file=sys.stderr)
        return 2
    except (RegistryError, OutcomeRefused, RuntimeError, ValueError) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
