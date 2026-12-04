"""Entry point. `make run` / `docker run` land here.

Default run: generate a labelled corpus from the development pool AND the
held-out pool, review both, and print the two reports side by side. The gap
between them is the over-fitting check.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .detectors.judge import build_judge
from .generate import generate
from .metrics import format_report, score
from .pipeline import CallGuard
from .policy import load_policy

DEFAULT_POLICY = Path(__file__).resolve().parents[2] / "policies" / "default_policy.yaml"


def _run_pool(policy, pool: str, n: int, seed: int, workers: int):
    guard = CallGuard(policy, judge=build_judge())
    labelled = generate(n, pool=pool, seed=seed)
    verdicts = guard.review_all((lc.transcript for lc in labelled), workers=workers)
    rep = score(labelled, verdicts, guard.stats.judge_invocations,
                [r.id for r in policy.rules])
    return labelled, verdicts, rep, guard


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="callguard",
        description="Audit autonomous voice-agent calls against a policy specification.")
    ap.add_argument("--policy", default=str(DEFAULT_POLICY))
    ap.add_argument("-n", "--calls", type=int, default=640,
                    help="calls per pool (default 640)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--pool", choices=["a", "b", "both"], default="both")
    ap.add_argument("--dump", metavar="PATH",
                    help="write verdicts as JSON lines")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    policy = load_policy(args.policy)
    judge_name = build_judge().name
    if not args.quiet:
        print(f"policy : {policy.name} (v{policy.version}, {len(policy.rules)} rules)")
        print(f"judge  : {judge_name}")

    pools = ["a", "b"] if args.pool == "both" else [args.pool]
    all_verdicts = []
    reports = {}
    for pool in pools:
        labelled, verdicts, rep, guard = _run_pool(
            policy, pool, args.calls, args.seed, args.workers)
        all_verdicts.extend(verdicts)
        reports[pool] = rep
        label = ("development pool A" if pool == "a"
                 else "HELD-OUT pool B (unseen phrasings)")
        if not args.quiet:
            print(format_report(rep, f"{label} — {args.calls} calls"))

    if len(reports) == 2 and not args.quiet:
        a, b = reports["a"].macro_f1, reports["b"].macro_f1
        drop = a - b
        print("\ngeneralisation check")
        print("====================")
        print(f"macro F1 on development pool A : {a:.3f}")
        print(f"macro F1 on held-out pool B    : {b:.3f}")
        print(f"drop                           : {drop:+.3f}")
        print("A large positive drop would indicate detectors fitted to the "
              "development phrasings rather than to the policy.")

    if args.dump:
        Path(args.dump).write_text(
            "\n".join(v.to_json() for v in all_verdicts) + "\n", encoding="utf-8")
        if not args.quiet:
            print(f"\nwrote {len(all_verdicts)} verdicts to {args.dump}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
