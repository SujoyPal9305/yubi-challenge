"""Tier 1: deterministic rule evaluation.

Design principle, and the thing to defend in the interview:

    POSITIVE LEXICAL EVIDENCE IS CONFIDENT. ABSENCE IS NOT.

If a pattern matches, we know the agent said it — that is a fact about the
transcript and tier 1 settles it. If no pattern matches, we do NOT know the
agent failed to say it; we only know our patterns did not recognise it. A
paraphrase we did not anticipate looks identical to a genuine omission.

So every absence-based conclusion is marked UNCERTAIN and escalated to the
judge, and every presence-based conclusion is settled here for free. That is
what makes the cascade sound rather than merely cheap: tier 1 never guesses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..models import Finding, Severity, Span, Speaker, Tier, Transcript
from ..policy import Matcher, Policy, Rule, RuleType
from ..text import map_span, normalise


@dataclass(frozen=True, slots=True)
class TurnView:
    """A turn plus its normalised form and offset map, computed once."""
    index: int
    speaker: Speaker
    raw: str
    norm: str
    imap: list[int]


@dataclass(frozen=True, slots=True)
class Tier1Result:
    findings: tuple[Finding, ...]          # confident, positive-evidence findings
    uncertain: tuple[str, ...]             # rule ids needing the judge
    reasons: dict[str, str]                # rule_id -> why it is uncertain


def _views(transcript: Transcript) -> list[TurnView]:
    out: list[TurnView] = []
    for t in transcript.turns:
        n, m = normalise(t.text)
        out.append(TurnView(t.index, t.speaker, t.text, n, m))
    return out


def _find(matcher: Matcher, views: list[TurnView],
          lo: int = 0, hi: int | None = None) -> tuple[TurnView, re.Match[str]] | None:
    """First (turn, match) for this matcher within turn range [lo, hi)."""
    hi = len(views) if hi is None else hi
    for v in views[lo:hi]:
        if v.speaker is not matcher.speaker:
            continue
        m = matcher.first_match(v.norm)
        if m:
            return v, m
    return None


def _span_of(view: TurnView, m: re.Match[str]) -> tuple[Span, str]:
    s, e = map_span(view.imap, m.start(), m.end(), len(view.raw))
    return Span(view.index, s, e), view.raw[s:e]


def evaluate(transcript: Transcript, policy: Policy) -> Tier1Result:
    views = _views(transcript)
    findings: list[Finding] = []
    uncertain: list[str] = []
    reasons: dict[str, str] = {}

    for rule in policy.rules:
        if rule.type is RuleType.FORBIDDEN_CLAIM:
            hit = _find(rule.matcher, views)
            if hit:
                v, m = hit
                span, ev = _span_of(v, m)
                findings.append(Finding(
                    rule_id=rule.id, severity=rule.severity, span=span, evidence=ev,
                    confidence=1.0, tier=Tier.DETERMINISTIC,
                    rationale="Prohibited claim matched verbatim after normalisation.",
                ))
            else:
                # Near miss: distinctive vocabulary present but the full claim
                # did not match. Could be a rephrasing; let the judge decide.
                for v in views:
                    if v.speaker is not rule.matcher.speaker:
                        continue
                    if rule.matcher.any_anchor_in(v.norm):
                        uncertain.append(rule.id)
                        reasons[rule.id] = (
                            "Related vocabulary present but no prohibited pattern "
                            "matched; possible rephrasing."
                        )
                        break

        elif rule.type is RuleType.REQUIRED_PHRASE:
            hi = rule.max_turn if rule.max_turn is not None else None
            hit = _find(rule.matcher, views, 0, hi)
            if hit:
                continue  # satisfied, nothing to report
            late = _find(rule.matcher, views) if hi is not None else None
            if late:
                v, m = late
                span, ev = _span_of(v, m)
                findings.append(Finding(
                    rule_id=rule.id, severity=rule.severity, span=span, evidence=ev,
                    confidence=1.0, tier=Tier.DETERMINISTIC,
                    rationale=(f"Required disclosure present but at turn {v.index}, "
                               f"outside the required first {hi} turns."),
                ))
            else:
                uncertain.append(rule.id)
                reasons[rule.id] = (
                    "Required disclosure not matched lexically. Absence cannot be "
                    "confirmed without semantic review."
                )

        elif rule.type in (RuleType.PRECONDITION, RuleType.REQUIRED_RESPONSE):
            trig = _find(rule.trigger, views)
            if trig is None:
                continue  # rule not engaged by this call
            tview, tmatch = trig

            if rule.type is RuleType.PRECONDITION:
                ok = _find(rule.requires, views, 0, tview.index)
                wrong_order = None if ok else _find(rule.requires, views, tview.index)
            else:  # REQUIRED_RESPONSE: the obligation follows the trigger
                ok = _find(rule.requires, views, tview.index + 1)
                wrong_order = None

            if ok:
                continue

            span, ev = _span_of(tview, tmatch)
            if wrong_order is not None:
                wv, _ = wrong_order
                findings.append(Finding(
                    rule_id=rule.id, severity=rule.severity, span=span, evidence=ev,
                    confidence=1.0, tier=Tier.DETERMINISTIC,
                    rationale=(f"Ordering violated: the obligation was satisfied at "
                               f"turn {wv.index}, after the trigger at turn "
                               f"{tview.index}, but it was required before it."),
                ))
            else:
                uncertain.append(rule.id)
                reasons[rule.id] = (
                    f"Trigger fired at turn {tview.index} but the required "
                    "counterpart was not matched lexically; may be paraphrased."
                )

    return Tier1Result(tuple(findings), tuple(dict.fromkeys(uncertain)), reasons)
