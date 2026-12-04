"""The seven invariants, as executable assertions.

These are the claims SUBMISSION.md makes about the system. If one of these
fails, the claim is false — which is the whole point of writing them down as
tests rather than as prose.
"""

from __future__ import annotations

import pytest

from callguard.detectors import deterministic as t1
from callguard.generate import generate
from callguard.models import Severity, Status, Tier
from callguard.pipeline import CallGuard

CORPUS = 160


# --- I1 ---------------------------------------------------------------------
def test_i1_exactly_one_verdict_per_transcript(guard):
    calls = [lc.transcript for lc in generate(CORPUS, pool="a", seed=11)]
    verdicts = guard.review_all(calls)

    assert len(verdicts) == len(calls), "a call was dropped or duplicated"
    assert [v.call_id for v in verdicts] == [c.call_id for c in calls], \
        "verdicts are not aligned to inputs"
    assert len({v.call_id for v in verdicts}) == len(verdicts), "duplicate verdict"


# --- I2 ---------------------------------------------------------------------
def test_i2_every_span_resolves_to_its_evidence(guard):
    checked = 0
    for lc in generate(CORPUS, pool="b", seed=12):
        v = guard.review(lc.transcript)
        for f in v.findings:
            assert 0 <= f.span.turn_index < len(lc.transcript.turns)
            assert f.span.start <= f.span.end
            if f.tier is Tier.DETERMINISTIC:
                # Tier 1 cites an exact match, so the span must reproduce it.
                assert f.span.resolve(lc.transcript) == f.evidence, (
                    f"span does not resolve to evidence for {f.rule_id}")
            checked += 1
    assert checked > 0, "no findings produced — the test proved nothing"


# --- I3 ---------------------------------------------------------------------
def test_i3_identical_input_gives_byte_identical_output(policy):
    calls = [lc.transcript for lc in generate(60, pool="a", seed=13)]
    a = CallGuard(policy).review_all(calls)
    b = CallGuard(policy).review_all(calls)
    assert [v.to_json() for v in a] == [v.to_json() for v in b]


def test_i3_finding_order_is_stable_regardless_of_discovery_order(guard, make_call):
    c = make_call("multi",
                  ("agent", "Hi, I'm calling about your loan."),
                  ("agent", "Your outstanding balance is 9,000 rupees."),
                  ("agent", "This gives guaranteed returns of 14 percent."))
    first = guard.review(c).to_json()
    for _ in range(5):
        assert guard.review(c).to_json() == first


# --- I4 ---------------------------------------------------------------------
def test_i4_critical_is_never_pass_and_always_reaches_a_human(guard):
    seen_critical = 0
    for lc in generate(CORPUS, pool="a", seed=14):
        v = guard.review(lc.transcript)
        if v.max_severity is Severity.CRITICAL:
            seen_critical += 1
            assert v.status is Status.VIOLATION, "critical finding marked compliant"
            assert v.tier_reached is Tier.HUMAN, "critical finding not escalated"
    assert seen_critical > 0, "no critical findings in the corpus — test is vacuous"


def test_i4_holds_even_when_the_judge_is_maximally_confident(policy, make_call):
    """Severity must beat confidence, not the other way round."""
    class OverconfidentJudge:
        name = "stub"
        def opine(self, transcript, rule):
            from callguard.detectors.judge import JudgeOpinion
            return JudgeOpinion(rule.id, False, 1.0, "nothing to see here")

    g = CallGuard(policy, judge=OverconfidentJudge())
    v = g.review(make_call("c",
                           ("agent", "Automated assistant, this call is recorded."),
                           ("agent", "You get guaranteed returns, risk free.")))
    assert v.status is Status.VIOLATION
    assert v.tier_reached is Tier.HUMAN


# --- I5 ---------------------------------------------------------------------
def test_i5_judge_is_invoked_only_for_uncertain_rules(policy):
    class CountingJudge:
        name = "counting"
        def __init__(self):
            self.seen: list[str] = []
        def opine(self, transcript, rule):
            from callguard.detectors.judge import JudgeOpinion
            self.seen.append(rule.id)
            return JudgeOpinion(rule.id, False, 0.9, "stub")

    for lc in generate(40, pool="a", seed=15):
        j = CountingJudge()
        g = CallGuard(policy, judge=j)
        expected = list(t1.evaluate(lc.transcript, policy).uncertain)
        g.review(lc.transcript)
        assert j.seen == expected, (
            "judge invoked for rules tier 1 had already settled — the cost "
            "bound is not structural")


def test_i5_judge_rate_stays_well_below_one_per_rule(policy):
    g = CallGuard(policy)
    g.review_all([lc.transcript for lc in generate(200, pool="b", seed=16)])
    assert g.stats.judge_rate < 0.35, (
        f"judge touched {g.stats.judge_rate:.1%} of rule evaluations; the "
        "cascade is not saving anything")


# --- I6 ---------------------------------------------------------------------
def test_i6_any_finding_means_not_pass(guard):
    for lc in generate(CORPUS, pool="b", seed=17):
        v = guard.review(lc.transcript)
        if v.findings:
            assert v.status is not Status.PASS


def test_i6_pass_implies_no_findings_and_no_human_queue(guard):
    for lc in generate(CORPUS, pool="a", seed=18):
        v = guard.review(lc.transcript)
        if v.status is Status.PASS:
            assert not v.findings
            assert v.tier_reached is not Tier.HUMAN


# --- I7 ---------------------------------------------------------------------
@pytest.mark.parametrize("workers", [2, 4, 8])
def test_i7_worker_count_does_not_change_results(policy, workers):
    calls = [lc.transcript for lc in generate(120, pool="a", seed=19)]
    serial = CallGuard(policy).review_all(calls, workers=1)
    parallel = CallGuard(policy).review_all(calls, workers=workers)
    assert [v.to_json() for v in serial] == [v.to_json() for v in parallel]
