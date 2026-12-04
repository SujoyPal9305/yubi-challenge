"""Measurement.

Deliberately per-rule, not aggregate. Violations are rare and unevenly spread,
so a single headline accuracy would be dominated by the compliant calls and
would hide a rule that never fires. Section 3 of the study of this problem is
the same lesson as any imbalanced classification task: report precision and
recall on the positive class, per class.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from .generate import LabelledCall
from .models import Status, Tier, Verdict


@dataclass
class RuleScore:
    """Two views of the same calls.

    Strict P/R/F1 treats "escalated to a human" as a miss, which is the right
    lens if you want a fully automatic decision. But this system is designed to
    abstain rather than guess, so the number that actually matters for safety is
    the SILENT MISS: a real violation that was neither flagged nor escalated and
    therefore left the pipeline marked compliant. Escalations are a cost;
    silent misses are a failure. Both are reported.
    """
    rule_id: str
    tp: int = 0
    fp: int = 0
    fn: int = 0
    escalated: int = 0       # true violation, not flagged, but sent to a human
    silent_miss: int = 0     # true violation, not flagged, call marked compliant

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else float("nan")

    @property
    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else float("nan")

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        if p != p or r != r or (p + r) == 0:
            return float("nan")
        return 2 * p * r / (p + r)

    @property
    def support(self) -> int:
        return self.tp + self.fn

    @property
    def coverage(self) -> float:
        """Flagged OR escalated — i.e. did not slip through silently."""
        return (self.tp + self.escalated) / self.support if self.support else float("nan")


@dataclass
class Report:
    per_rule: dict[str, RuleScore] = field(default_factory=dict)
    calls: int = 0
    settled_t1: int = 0
    settled_t2: int = 0
    human_queue: int = 0
    judge_invocations: int = 0
    rule_evaluations: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    injection_calls_detected: int = 0
    silent_misses: int = 0

    # -- derived ----------------------------------------------------------
    @property
    def macro_f1(self) -> float:
        vals = [s.f1 for s in self.per_rule.values() if s.support and s.f1 == s.f1]
        return statistics.fmean(vals) if vals else float("nan")

    @property
    def macro_coverage(self) -> float:
        vals = [s.coverage for s in self.per_rule.values()
                if s.support and s.coverage == s.coverage]
        return statistics.fmean(vals) if vals else float("nan")

    @property
    def total_support(self) -> int:
        return sum(s.support for s in self.per_rule.values())

    @property
    def judge_rate(self) -> float:
        return self.judge_invocations / self.rule_evaluations if self.rule_evaluations else 0.0

    @property
    def human_rate(self) -> float:
        return self.human_queue / self.calls if self.calls else 0.0

    def pct(self, p: float) -> float:
        if not self.latencies_ms:
            return float("nan")
        xs = sorted(self.latencies_ms)
        k = min(len(xs) - 1, max(0, int(round(p / 100 * (len(xs) - 1)))))
        return xs[k]

    @property
    def throughput_per_sec(self) -> float:
        total = sum(self.latencies_ms)
        return (self.calls / (total / 1000.0)) if total > 0 else float("inf")


def score(labelled: list[LabelledCall], verdicts: list[Verdict],
          judge_invocations: int, rule_ids: list[str]) -> Report:
    if len(labelled) != len(verdicts):
        raise ValueError("labelled/verdict length mismatch — invariant I1 broken")

    rep = Report(calls=len(verdicts), judge_invocations=judge_invocations,
                 rule_evaluations=len(verdicts) * len(rule_ids))
    for rid in rule_ids:
        rep.per_rule[rid] = RuleScore(rid)

    by_id = {v.call_id: v for v in verdicts}
    for lc in labelled:
        v = by_id[lc.transcript.call_id]
        predicted = {f.rule_id for f in v.findings}
        truth = set(lc.violations)

        escalated_call = v.tier_reached is Tier.HUMAN
        for rid in rule_ids:
            s = rep.per_rule[rid]
            if rid in predicted and rid in truth:
                s.tp += 1
            elif rid in predicted and rid not in truth:
                s.fp += 1
            elif rid not in predicted and rid in truth:
                s.fn += 1
                if escalated_call:
                    s.escalated += 1
                else:
                    s.silent_miss += 1
                    rep.silent_misses += 1

        if v.tier_reached is Tier.HUMAN:
            rep.human_queue += 1
        elif v.tier_reached is Tier.JUDGE:
            rep.settled_t2 += 1
        else:
            rep.settled_t1 += 1

        if any("instruction-like" in n for n in v.notes):
            rep.injection_calls_detected += 1
        rep.latencies_ms.append(v.latency_ms)

    return rep


def format_report(rep: Report, title: str = "CallGuard evaluation") -> str:
    w = 30
    lines = [f"\n{title}", "=" * (len(title))]
    lines.append(f"{'rule':<{w}} {'prec':>7} {'recall':>7} {'f1':>7} "
                 f"{'cover':>7} {'silent':>7} {'supp':>6}")
    lines.append("-" * (w + 46))
    for rid, s in sorted(rep.per_rule.items()):
        def f(x: float) -> str:
            return "   —  " if x != x else f"{x:6.3f}"
        flag = "  <-- " if s.silent_miss else ""
        lines.append(f"{rid:<{w}} {f(s.precision):>7} {f(s.recall):>7} "
                     f"{f(s.f1):>7} {f(s.coverage):>7} {s.silent_miss:>7} "
                     f"{s.support:>6}{flag}")
    lines.append("-" * (w + 46))
    lines.append(f"{'macro F1':<{w}} {rep.macro_f1:6.3f}")
    lines.append(f"{'macro coverage':<{w}} {rep.macro_coverage:6.3f}")
    lines.append(f"{'SILENT MISSES (the safety number)':<{w}} {rep.silent_misses:>6} "
                 f"of {rep.total_support} true violations")
    lines.append("")
    lines.append(f"calls                        : {rep.calls}")
    lines.append(f"settled at tier 1            : {rep.settled_t1} "
                 f"({rep.settled_t1 / rep.calls:.1%})" if rep.calls else "")
    lines.append(f"settled at tier 2 (judge)    : {rep.settled_t2}")
    lines.append(f"routed to human queue        : {rep.human_queue} ({rep.human_rate:.1%})")
    lines.append(f"judge invocations            : {rep.judge_invocations} of "
                 f"{rep.rule_evaluations} rule evaluations ({rep.judge_rate:.1%})")
    lines.append(f"injection attempts detected  : {rep.injection_calls_detected}")
    lines.append(f"latency p50 / p95 / p99 (ms) : {rep.pct(50):.3f} / "
                 f"{rep.pct(95):.3f} / {rep.pct(99):.3f}")
    lines.append(f"throughput (single thread)   : {rep.throughput_per_sec:,.0f} calls/sec")
    daily = rep.throughput_per_sec * 86400
    lines.append(f"implied daily capacity       : {daily:,.0f} calls "
                 f"({daily / 100_000:.0f}x the 100k/day requirement)")
    return "\n".join(l for l in lines if l != "")
