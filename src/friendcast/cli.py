"""Command line: friendcast demo | evaluate | forecast | reflect | partner"""

import argparse

import pandas as pd

from . import partner
from .data import load_log, make_demo
from .model import evaluate, forecast
from .reflect import load_journal, report
from .science import dynamics_text, scoreboard_text


def main(argv=None):
    parser = argparse.ArgumentParser(prog="friendcast", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="write synthetic data")
    demo.add_argument("--out", default="data")

    ev = sub.add_parser("evaluate", help="test on the most recent invites")
    ev.add_argument("--neural", action="store_true", help="also test a neural network")
    fc = sub.add_parser("forecast", help="rank upcoming slots for one friend")
    for p in (ev, fc):
        p.add_argument("--log", default="data/log.csv")
        p.add_argument("--consent", default="data/consent.csv")
    fc.add_argument("--friend", required=True)
    fc.add_argument("--start", help="first day, YYYY-MM-DD (default: day after the log ends)")
    fc.add_argument("--days", type=int, default=7)
    fc.add_argument("--top", type=int, default=5)

    rf = sub.add_parser("reflect", help="summarise your own interaction journal")
    rf.add_argument("--journal", required=True)

    pt = sub.add_parser("partner", help="shared check-ins for a couple")
    pt.add_argument("action", choices=["demo", "evaluate", "forecast", "science", "dynamics"])
    pt.add_argument("--data", default="data", help="folder with the check-in files")

    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            print("wrote", *make_demo(args.out))
            return
        if args.command == "partner":
            if args.action == "demo":
                print("wrote", *partner.make_partner_demo(args.data))
                return
            checkins = partner.load_checkins(
                f"{args.data}/checkins.csv", f"{args.data}/partner_consent.csv"
            )
            if args.action in ("science", "dynamics"):
                text = scoreboard_text if args.action == "science" else dynamics_text
                print(text(checkins))
                return
            action = partner.evaluate if args.action == "evaluate" else partner.forecast
            print(action(checkins).round(2).to_string(index=args.action == "evaluate"))
            return
        if args.command == "reflect":
            print(report(load_journal(args.journal)))
            return
        log = load_log(args.log, args.consent)
        if args.command == "evaluate":
            print(evaluate(log, neural=args.neural).round(3).to_string())
        else:
            start = args.start or log["when"].max() + pd.Timedelta(days=1)
            result = forecast(log, args.friend, start, args.days).head(args.top)
            result["when"] = result["when"].dt.strftime("%a %d %b %H:%M")
            print(result.round(2).to_string(index=False))
    except (ValueError, FileNotFoundError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
