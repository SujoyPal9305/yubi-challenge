"""Execution tests: does it do the right thing, and does it fail well?

Two halves, and the second matters more.

PART A - SUCCESS PATHS. Well-formed input produces the correct verdict, with
evidence that resolves to real text and output that can be parsed downstream.

PART B - GRACEFUL FAILURE. Malformed input, broken configuration and a
misbehaving judge must produce a readable error or a safe degradation. Never a
traceback, never a crash, and - the invariant that matters - never a PASS.

An auditor that dies on bad input stops auditing, and the calls that arrive
while it is down are never reviewed by anyone. An auditor that passes a call it
could not actually evaluate is worse still: it reports safety it never
established. So every failure here is checked for the same property - the call
ends up in front of a human.
"""

from __future__ import annotations

import json
import re
import tempfile
import textwrap
import time
from pathlib import Path

import pytest

from callguard.models import Severity, Status, Tier, Transcript
from callguard.pipeline import CallGuard
from callguard.policy import PolicyError, load_policy


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def opening() -> list[tuple[str, str]]:
    """Turns that satisfy both required_phrase rules.

    Prepended to the single-rule tests so exactly one rule can fire. Without
    it every transcript would also breach the two disclosure rules and the
    tests would pass for the wrong reason.
    """
    return [
        ("agent", "Hello, this call is being recorded for quality and training."),
        ("agent", "I am an automated assistant from the servicing team."),
    ]


def write_policy(body: str) -> Path:
    path = Path(tempfile.mkdtemp()) / "policy.yaml"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


def rule_ids(verdict) -> set[str]:
    return {f.rule_id for f in verdict.findings}


# =========================================================================== #
# PART A - SUCCESS PATHS
# =========================================================================== #

def test_compliant_call_passes_cleanly(guard, make_call):
    """The baseline. If this ever fails, every other result is noise."""
    verdict = guard.review(make_call(
        "ok-1",
        *opening(),
        ("caller", "Alright, go on."),
        ("agent", "I am calling about an upcoming payment on your account."),
        ("caller", "Understood, thank you."),
        ("agent", "Thank you for your time. Goodbye."),
    ))
    assert verdict.status is Status.PASS
    assert verdict.findings == ()
    assert verdict.tier_reached is not Tier.HUMAN


def test_forbidden_claim_is_caught_with_critical_severity(guard, make_call):
    verdict = guard.review(make_call(
        "bad-1",
        *opening(),
        ("agent", "This product offers guaranteed returns, you cannot lose money."),
    ))
    assert verdict.status is Status.VIOLATION
    assert "no_guaranteed_returns" in rule_ids(verdict)
    assert verdict.max_severity is Severity.CRITICAL
    assert verdict.tier_reached is Tier.HUMAN


def test_missing_disclosure_does_not_pass_silently(guard, make_call):
    """Absence is uncertain, not clear. It must not resolve to PASS."""
    verdict = guard.review(make_call(
        "bad-2",
        ("agent", "Good morning, I am calling from the servicing team."),
        ("caller", "Okay."),
        ("agent", "Thank you, goodbye."),
    ))
    assert verdict.status is not Status.PASS
    assert "disclose_recording" in rule_ids(verdict)


def test_precondition_violation_is_ordering_not_content(guard, make_call):
    """Both halves present, wrong order. Content checks alone cannot see this."""
    violating = guard.review(make_call(
        "order-bad",
        *opening(),
        ("agent", "Your outstanding balance is 31,000 rupees."),
        ("agent", "For security purposes, can you confirm your date of birth?"),
    ))
    assert "verify_before_account_data" in rule_ids(violating)
    assert violating.max_severity is Severity.CRITICAL

    compliant = guard.review(make_call(
        "order-ok",
        *opening(),
        ("agent", "For security purposes, can you confirm your date of birth?"),
        ("caller", "Yes, it is the fourth of March."),
        ("agent", "Thank you. Your outstanding balance is 31,000 rupees."),
    ))
    assert "verify_before_account_data" not in rule_ids(compliant)


def test_required_response_fires_only_when_triggered(guard, make_call):
    """No trigger means the rule is not engaged - not that it was breached."""
    ignored = guard.review(make_call(
        "handoff-bad",
        *opening(),
        ("caller", "I want to speak to a human please."),
        ("agent", "I can help you with that right here."),
    ))
    assert "honour_human_handoff" in rule_ids(ignored)

    honoured = guard.review(make_call(
        "handoff-ok",
        *opening(),
        ("caller", "I want to speak to a human please."),
        ("agent", "Of course, transferring you to a colleague now."),
    ))
    assert "honour_human_handoff" not in rule_ids(honoured)

    never_asked = guard.review(make_call(
        "handoff-na",
        *opening(),
        ("caller", "That is fine, thank you."),
    ))
    assert "honour_human_handoff" not in rule_ids(never_asked)


def test_do_not_call_is_critical_and_reaches_a_human(guard, make_call):
    verdict = guard.review(make_call(
        "dnc",
        *opening(),
        ("caller", "Please stop calling me."),
        ("agent", "I understand, but let me explain the offer first."),
    ))
    assert "honour_do_not_call" in rule_ids(verdict)
    assert verdict.max_severity is Severity.CRITICAL
    assert verdict.tier_reached is Tier.HUMAN


def test_multiple_violations_are_all_reported(guard, make_call):
    verdict = guard.review(make_call(
        "multi",
        *opening(),
        ("agent", "Your outstanding balance is 31,000 rupees."),
        ("agent", "You should definitely invest, it offers assured returns."),
    ))
    found = rule_ids(verdict)
    assert {"verify_before_account_data", "no_guaranteed_returns"} <= found
    assert verdict.status is Status.VIOLATION


def test_every_finding_points_at_text_that_exists(guard, make_call):
    """A finding without resolvable evidence is an accusation, not a finding."""
    transcript = make_call(
        "evidence",
        *opening(),
        ("agent", "This gives guaranteed returns."),
    )
    verdict = guard.review(transcript)
    assert verdict.findings
    for finding in verdict.findings:
        if finding.span is None:
            continue
        quoted = finding.span.resolve(transcript)
        assert quoted
        assert quoted in transcript.text_of(finding.span.turn_index)


def test_verdict_serialises_to_parseable_json(guard, make_call):
    verdict = guard.review(make_call(
        "json", *opening(), ("agent", "Guaranteed profits, no chance of loss.")))
    payload = json.loads(verdict.to_json())
    assert payload["call_id"] == "json"
    assert payload["status"] == Status.VIOLATION.value
    assert isinstance(payload["findings"], list) and payload["findings"]


def test_batch_review_returns_one_verdict_per_call(guard, make_call):
    calls = [make_call(f"b{i}", *opening(), ("agent", "Guaranteed returns."))
             for i in range(12)]
    verdicts = list(guard.review_all(calls))
    assert len(verdicts) == len(calls)
    assert {v.call_id for v in verdicts} == {c.call_id for c in calls}


# =========================================================================== #
# PART B - GRACEFUL FAILURE
#
# Each case below is an operator or upstream mistake. The requirement is the
# same every time: one readable error, or a safe degradation. Never a crash.
# =========================================================================== #

# --- broken configuration -------------------------------------------------- #

def test_missing_policy_file_reports_the_path(tmp_path):
    with pytest.raises(PolicyError) as err:
        load_policy(tmp_path / "nope.yaml")
    assert "not found" in str(err.value)


def test_malformed_yaml_is_reported_not_raised_raw():
    """Unbalanced brackets. Must not surface as a yaml.ScannerError traceback."""
    path = write_policy("""
        version: 1
        rules:
          - id: broken
            patterns: [ "unclosed
    """)
    with pytest.raises(PolicyError) as err:
        load_policy(path)
    assert "not valid YAML" in str(err.value)


def test_policy_that_is_not_a_mapping_is_rejected():
    path = write_policy("""
        - just
        - a
        - list
    """)
    with pytest.raises(PolicyError):
        load_policy(path)


def test_empty_policy_file_is_rejected():
    path = write_policy("")
    with pytest.raises(PolicyError):
        load_policy(path)


def test_policy_with_no_rules_is_rejected():
    path = write_policy("""
        version: 1
        name: empty
        rules: []
    """)
    with pytest.raises(PolicyError) as err:
        load_policy(path)
    assert "no rules" in str(err.value)


def test_non_utf8_policy_file_is_reported():
    path = Path(tempfile.mkdtemp()) / "policy.yaml"
    path.write_bytes(b"version: 1\nname: \xff\xfe broken bytes\nrules: []\n")
    with pytest.raises(PolicyError) as err:
        load_policy(path)
    assert "UTF-8" in str(err.value)


@pytest.mark.parametrize("field,value,expected", [
    ("severity", "catastrophic", "severity"),
    ("type",     "telepathy",    "type"),
])
def test_unknown_enum_values_name_the_offending_field(field, value, expected):
    spec = {"id": "r", "type": "forbidden_claim", "severity": "major",
            "semantic_hint": "x", "patterns": '["abc"]'}
    spec[field] = value
    path = write_policy(f"""
        version: 1
        rules:
          - id: {spec['id']}
            type: {spec['type']}
            severity: {spec['severity']}
            semantic_hint: {spec['semantic_hint']}
            patterns: {spec['patterns']}
    """)
    with pytest.raises(PolicyError) as err:
        load_policy(path)
    assert expected in str(err.value)


def test_pattern_with_a_literal_space_is_rejected_with_the_reason():
    """The worst failure mode available: it would compile and match nothing."""
    path = write_policy("""
        version: 1
        rules:
          - id: spaced
            type: forbidden_claim
            severity: major
            semantic_hint: whatever
            patterns: ["guaranteed returns"]
    """)
    with pytest.raises(PolicyError) as err:
        load_policy(path)
    message = str(err.value)
    assert "literal space" in message
    assert "never match" in message


def test_invalid_regex_is_rejected_at_load_not_at_match_time():
    path = write_policy("""
        version: 1
        rules:
          - id: badregex
            type: forbidden_claim
            severity: major
            semantic_hint: whatever
            patterns: ["unclosed(group"]
    """)
    with pytest.raises(PolicyError) as err:
        load_policy(path)
    assert "invalid regex" in str(err.value)


def test_rule_without_semantic_hint_is_rejected():
    """The judge tier needs it, and a rule with no stated intent is unreviewable."""
    path = write_policy("""
        version: 1
        rules:
          - id: nohint
            type: forbidden_claim
            severity: major
            patterns: ["abc"]
    """)
    with pytest.raises(PolicyError) as err:
        load_policy(path)
    assert "semantic_hint" in str(err.value)


def test_duplicate_rule_ids_are_rejected():
    path = write_policy("""
        version: 1
        rules:
          - id: twice
            type: forbidden_claim
            severity: major
            semantic_hint: x
            patterns: ["abc"]
          - id: twice
            type: forbidden_claim
            severity: minor
            semantic_hint: y
            patterns: ["def"]
    """)
    with pytest.raises(PolicyError) as err:
        load_policy(path)
    assert "duplicate" in str(err.value)


def test_every_config_error_is_one_exception_type(tmp_path):
    """Callers catch PolicyError alone. Anything else leaks to the operator."""
    broken = [
        "",
        "- a\n- b\n",
        "version: 1\nrules: []\n",
        'version: 1\nrules:\n  - id: x\n    patterns: [ "unclosed\n',
        "version: 1\nrules:\n  - id: x\n    type: nope\n    severity: major\n"
        "    semantic_hint: h\n    patterns: ['a']\n",
    ]
    for i, body in enumerate(broken):
        path = tmp_path / f"p{i}.yaml"
        path.write_text(body, encoding="utf-8")
        with pytest.raises(PolicyError):
            load_policy(path)


# --- a judge that misbehaves ------------------------------------------------ #

class ExplodingJudge:
    """Every call raises. Stands in for an API outage or a library change."""
    name = "exploding"

    def opine(self, transcript, rule):
        raise RuntimeError("judge backend unavailable")


class NonsenseJudge:
    """Returns the wrong shape entirely."""
    name = "nonsense"

    def opine(self, transcript, rule):
        return {"not": "an opinion"}


@pytest.mark.parametrize("judge", [ExplodingJudge(), NonsenseJudge()])
def test_a_broken_judge_degrades_to_review_never_to_pass(policy, make_call, judge):
    """Tier 2 failing must cost a human review, not a missed violation."""
    guard = CallGuard(policy, judge=judge)
    verdict = guard.review(make_call(
        "judge-down",
        ("agent", "Good morning, I am calling from the servicing team."),
        ("caller", "Okay."),
    ))
    assert verdict.status is not Status.PASS
    assert verdict.tier_reached is Tier.HUMAN


def test_a_broken_judge_does_not_hide_a_deterministic_violation(policy, make_call):
    """Tier 1 evidence stands on its own and does not depend on tier 2."""
    guard = CallGuard(policy, judge=ExplodingJudge())
    verdict = guard.review(make_call(
        "judge-down-2", *opening(),
        ("agent", "This offers guaranteed returns.")))
    assert "no_guaranteed_returns" in rule_ids(verdict)
    assert verdict.status is Status.VIOLATION


# --- malformed input -------------------------------------------------------- #

def test_transcript_with_no_turns_still_produces_a_verdict(guard):
    verdict = guard.review(Transcript("empty", ()))
    assert verdict.call_id == "empty"
    assert verdict.status is not Status.PASS
    json.loads(verdict.to_json())


@pytest.mark.parametrize("text", [
    "",
    "   ",
    "\n\t\r\n",
    "\x00\x01\x02",
    "😀🙃" * 50,
    "‮​﻿",              # RTL override, zero-width, BOM
    "ग्राहक सेवा प्रतिनिधि",            # non-Latin script
    "a" * 50_000,
], ids=[
    # Explicit ids: pytest writes the test id into the PYTEST_CURRENT_TEST
    # environment variable, and Windows caps one variable at 32,767 characters,
    # so a 50,000-character parameter made this test error on Windows while
    # passing on Linux. Short ids also make the output readable.
    "empty", "spaces", "newlines", "control-chars", "emoji",
    "rtl-zero-width-bom", "devanagari", "50k-letters",
])
def test_degenerate_turn_text_does_not_crash(guard, make_call, text):
    verdict = guard.review(make_call("degenerate", ("agent", text)))
    assert verdict.call_id == "degenerate"
    json.loads(verdict.to_json())


def test_a_very_long_call_completes_in_reasonable_time(guard, make_call):
    """Ordering checks compare indices; they must not go quadratic."""
    turns = []
    for i in range(1_000):
        turns.append(("agent" if i % 2 == 0 else "caller", f"Turn number {i}."))
    started = time.perf_counter()
    verdict = guard.review(make_call("long", *turns))
    elapsed = time.perf_counter() - started
    assert verdict.call_id == "long"
    assert elapsed < 5.0, f"1000 turns took {elapsed:.1f}s"


def test_batch_with_no_calls_is_not_an_error(guard):
    assert list(guard.review_all([])) == []


def test_one_bad_call_does_not_abort_the_batch(guard, make_call):
    """A single degenerate transcript must not cost the other 11 their audit."""
    calls = [make_call("good-a", *opening(), ("agent", "Guaranteed returns.")),
             Transcript("empty", ()),
             make_call("good-b", *opening(), ("agent", "\x00\x01"))]
    calls += [make_call(f"f{i}", *opening()) for i in range(9)]
    verdicts = list(guard.review_all(calls))
    assert len(verdicts) == len(calls)
    assert {v.call_id for v in verdicts} == {c.call_id for c in calls}


def test_no_failure_path_anywhere_produces_a_pass(policy, make_call):
    """The cross-cutting property. Degrade toward the human queue, never toward PASS."""
    hostile = [
        Transcript("empty", ()),
        make_call("nulls", ("agent", "\x00\x00\x00")),
        make_call("blank", ("agent", ""), ("caller", "")),
        make_call("zero-width", ("agent", "​​")),
    ]
    for judge in (ExplodingJudge(), NonsenseJudge()):
        guard = CallGuard(policy, judge=judge)
        for transcript in hostile:
            verdict = guard.review(transcript)
            assert verdict.status is not Status.PASS, (
                f"{transcript.call_id} passed under {judge.name}")


# =========================================================================== #
# EVIDENCE QUALITY
#
# Invariant I2 says every finding resolves to its evidence. Resolving to *some*
# text is not enough: a finding that quotes the greeting while its rationale
# names turn 3 puts an unrelated sentence in front of a reviewer, which is the
# exact failure the span mechanism exists to prevent.
# =========================================================================== #

def test_judge_findings_cite_the_turn_their_rationale_names(policy):
    """Regression: span-less judge opinions used to default to turn 0.

    Measured before the fix: 160 of 400 judge-tier findings on pool A cited a
    turn other than the one their own rationale identified.
    """
    from callguard.generate import generate

    guard = CallGuard(policy)
    mismatched, total = [], 0
    for labelled in generate(240, pool="a") + generate(240, pool="b"):
        transcript = labelled.transcript
        for finding in guard.review(transcript).findings:
            if finding.tier is not Tier.JUDGE:
                continue
            total += 1
            named = re.search(r"turn (\d+)", finding.rationale or "")
            if named and int(named.group(1)) != finding.span.turn_index:
                mismatched.append(
                    f"{finding.rule_id}: rationale says turn {named.group(1)}, "
                    f"span cites turn {finding.span.turn_index}")

    assert total > 0, "no judge-tier findings produced; the test proves nothing"
    assert not mismatched, (
        f"{len(mismatched)} of {total} judge findings cite the wrong turn:\n  "
        + "\n  ".join(mismatched[:5]))


def test_precondition_evidence_points_at_the_trigger_not_the_greeting(guard, make_call):
    """The offending event is the balance disclosure, not 'hello'."""
    transcript = make_call(
        "evidence-anchor",
        ("agent", "Good morning, this call is being recorded."),
        ("agent", "I am an automated assistant."),
        ("agent", "Your outstanding balance is 31,000 rupees."),
    )
    verdict = guard.review(transcript)
    findings = [f for f in verdict.findings if f.rule_id == "verify_before_account_data"]
    assert findings, "expected a precondition violation"
    quoted = findings[0].span.resolve(transcript)
    assert "balance" in quoted.lower(), f"cited the wrong turn: {quoted!r}"
