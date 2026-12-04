"""The cascade, and the place where the system's invariants are enforced.

Flow per call:

    tier 1 (deterministic)  ──► confident findings, settled here, no model cost
            │
            └─ uncertain rules only ──► tier 2 (judge)
                                            │
                                            ├─ confident  ──► settled
                                            └─ not confident ──► tier 3 human queue

Invariants enforced here and asserted in tests/test_invariants.py:

  I1  Exactly one Verdict per input transcript. None dropped, none duplicated.
  I2  Every Finding carries a Span that resolves to its evidence string.
  I3  Determinism: identical input produces byte-identical JSON output.
  I4  Any CRITICAL finding is never PASS and always enters the human queue,
      whatever the confidence. Severity overrides confidence, never the reverse.
  I5  The judge is invoked only for rules tier 1 marked uncertain — the cost
      bound is structural, not advisory.
  I6  A verdict with any finding is never PASS.
  I7  Worker count does not affect results.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Iterable, Protocol

from .detectors import deterministic as t1
from .detectors.judge import (SETTLE_THRESHOLD, JudgeOpinion, build_judge,
                              detect_injection, opinion_to_finding)
from .models import Finding, Severity, Status, Tier, Transcript, Verdict
from .policy import Policy, Rule


class Judge(Protocol):
    name: str
    def opine(self, transcript: Transcript, rule: Rule) -> JudgeOpinion: ...


@dataclass
class RunStats:
    """Cost accounting. The headline number in SUBMISSION.md comes from here."""
    calls: int = 0
    judge_invocations: int = 0
    rules_evaluated: int = 0
    human_queue: int = 0
    latencies_ms: list[float] = field(default_factory=list)

    @property
    def judge_rate(self) -> float:
        return self.judge_invocations / self.rules_evaluated if self.rules_evaluated else 0.0


class CallGuard:
    def __init__(self, policy: Policy, judge: Judge | None = None,
                 settle_threshold: float = SETTLE_THRESHOLD) -> None:
        self.policy = policy
        self.judge = judge if judge is not None else build_judge()
        self.settle_threshold = settle_threshold
        self.stats = RunStats()

    # -- single call ------------------------------------------------------
    def review(self, transcript: Transcript) -> Verdict:
        started = time.perf_counter()
        notes: list[str] = list(detect_injection(transcript))

        result = t1.evaluate(transcript, self.policy)
        findings: list[Finding] = list(result.findings)
        needs_human = False

        for rule_id in result.uncertain:                      # I5: only these
            rule = self.policy.by_id(rule_id)
            self.stats.judge_invocations += 1

            # The judge is the one component that can fail at runtime: it may
            # call out to a model, and a judge is pluggable, so its code is not
            # necessarily ours. Any failure - an exception, a malformed reply,
            # or an answer about a different rule - is treated as abstention
            # and escalated. Tier 2 breaking costs a human review; it must
            # never cost a missed violation, and must never pass the call.
            try:
                op = self.judge.opine(transcript, rule)
                if op.rule_id != rule.id:
                    raise ValueError(
                        f"judge answered about {op.rule_id!r}, asked about {rule.id!r}")
                confidence = float(op.confidence)
                bool(op.violated)
            except Exception as exc:                          # noqa: BLE001
                needs_human = True
                notes.append(
                    f"{rule_id}: judge unavailable or returned an invalid reply "
                    f"({type(exc).__name__}) — escalated for human review"
                )
                continue

            if confidence < self.settle_threshold:
                needs_human = True
                notes.append(
                    f"{rule_id}: judge confidence {confidence:.2f} below "
                    f"{self.settle_threshold:.2f} — routed for human review "
                    f"({result.reasons.get(rule_id, '')})".strip()
                )
                continue
            if op.violated:
                findings.append(opinion_to_finding(op, rule, transcript))

        self.stats.rules_evaluated += len(self.policy.rules)
        self.stats.calls += 1

        # --- invariant enforcement, in one place ---
        max_sev = max((f.severity for f in findings), key=lambda s: s.rank, default=None)

        if max_sev is Severity.CRITICAL:        # I4: severity beats confidence
            status = Status.VIOLATION
            tier = Tier.HUMAN
            needs_human = True
            notes.append("critical finding: mandatory human confirmation before action")
        elif findings:                          # I6
            status = Status.VIOLATION
            tier = Tier.HUMAN if needs_human else (
                Tier.JUDGE if any(f.tier is Tier.JUDGE for f in findings)
                else Tier.DETERMINISTIC)
        elif needs_human:
            status = Status.NEEDS_REVIEW
            tier = Tier.HUMAN
        else:
            status = Status.PASS
            tier = Tier.JUDGE if result.uncertain else Tier.DETERMINISTIC

        if needs_human:
            self.stats.human_queue += 1

        elapsed = (time.perf_counter() - started) * 1000.0
        self.stats.latencies_ms.append(elapsed)

        return Verdict(
            call_id=transcript.call_id,
            status=status,
            findings=tuple(sorted(findings, key=lambda f: f.sort_key())),
            tier_reached=tier,
            judge_invoked=bool(result.uncertain),
            latency_ms=elapsed,
            notes=tuple(notes),
        )

    # -- batch ------------------------------------------------------------
    def review_all(self, transcripts: Iterable[Transcript],
                   workers: int = 1) -> list[Verdict]:
        items = list(transcripts)
        if workers <= 1:
            return [self.review(t) for t in items]
        # I7: compute concurrently, then restore input order explicitly.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            out = list(pool.map(self.review, items))
        order = {t.call_id: i for i, t in enumerate(items)}
        out.sort(key=lambda v: order[v.call_id])
        return out
