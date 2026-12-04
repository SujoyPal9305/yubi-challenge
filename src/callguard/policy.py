"""Policy loading and validation.

The policy is data. This module turns the YAML into validated objects and
fails loudly at load time rather than silently mis-enforcing at runtime —
a policy that cannot possibly match is a safety bug, not a warning.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

from .models import Severity, Speaker
from .text import pattern_is_normalised


class RuleType(str, Enum):
    REQUIRED_PHRASE = "required_phrase"
    FORBIDDEN_CLAIM = "forbidden_claim"
    PRECONDITION = "precondition"
    REQUIRED_RESPONSE = "required_response"


class PolicyError(ValueError):
    """Raised at load time. Never swallowed."""


# Two thresholds, deliberately different.
#   MIN_ANCHOR    - liberal. Used to decide whether to ESCALATE for review.
#                   Over-triggering here costs a review, which is cheap.
#   STRONG_ANCHOR - conservative. Used to CONFIRM a match in the judge.
#                   Over-triggering here asserts a violation, which is not cheap.
# "invest" (6) is a substring of "investment" and must never confirm anything;
# "forsecuritypurposes" (19) is distinctive enough to.
MIN_ANCHOR = 6
STRONG_ANCHOR = 9


def _extract_anchors(raw_patterns: tuple[str, ...]) -> tuple[str, ...]:
    """Literal alphabetic runs inside the rule's regexes.

    Derived from the policy at load time, so adding a rule to the YAML
    automatically gets near-miss and absence handling with no code change.
    Used for two things:
      * tier 1 near-miss detection (some vocabulary present, pattern not matched)
      * judge absence confidence (NO vocabulary anywhere is strong evidence the
        thing was genuinely never said, as opposed to said differently)
    """
    out: set[str] = set()
    for p in raw_patterns:
        out.update(re.findall(r"[a-z]{%d,}" % MIN_ANCHOR, p))
    return tuple(sorted(out, key=len, reverse=True))


@dataclass(frozen=True, slots=True)
class Matcher:
    speaker: Speaker
    patterns: tuple[re.Pattern[str], ...]
    raw: tuple[str, ...]
    anchors: tuple[str, ...] = ()
    strong_anchors: tuple[str, ...] = ()

    def first_match(self, normalised: str) -> re.Match[str] | None:
        for p in self.patterns:
            m = p.search(normalised)
            if m:
                return m
        return None

    def any_anchor_in(self, normalised: str) -> bool:
        return any(a in normalised for a in self.anchors)


@dataclass(frozen=True, slots=True)
class Rule:
    id: str
    description: str
    type: RuleType
    severity: Severity
    semantic_hint: str
    speaker: Speaker | None = None
    matcher: Matcher | None = None          # required_phrase / forbidden_claim
    trigger: Matcher | None = None          # precondition / required_response
    requires: Matcher | None = None         # precondition / required_response
    max_turn: int | None = None             # required_phrase window


@dataclass(frozen=True, slots=True)
class Policy:
    version: int
    name: str
    rules: tuple[Rule, ...]

    def by_id(self, rule_id: str) -> Rule:
        for r in self.rules:
            if r.id == rule_id:
                return r
        raise KeyError(rule_id)


def _build_matcher(spec: dict[str, Any], where: str) -> Matcher:
    if "patterns" not in spec or not spec["patterns"]:
        raise PolicyError(f"{where}: at least one pattern is required")
    speaker_raw = spec.get("speaker", "agent")
    try:
        speaker = Speaker(speaker_raw)
    except ValueError as exc:
        raise PolicyError(f"{where}: unknown speaker {speaker_raw!r}") from exc

    compiled: list[re.Pattern[str]] = []
    for pat in spec["patterns"]:
        if not pattern_is_normalised(pat):
            raise PolicyError(
                f"{where}: pattern {pat!r} contains a literal space. Patterns are "
                "matched against normalised text, which has no whitespace, so this "
                "could never match."
            )
        try:
            compiled.append(re.compile(pat))
        except re.error as exc:
            raise PolicyError(f"{where}: invalid regex {pat!r}: {exc}") from exc

    raw = tuple(spec["patterns"])
    anchors = _extract_anchors(raw)
    return Matcher(speaker=speaker, patterns=tuple(compiled), raw=raw,
                   anchors=anchors,
                   strong_anchors=tuple(a for a in anchors if len(a) >= STRONG_ANCHOR))


def _build_rule(raw: dict[str, Any], idx: int) -> Rule:
    where = f"rule[{idx}]"
    for key in ("id", "type", "severity"):
        if key not in raw:
            raise PolicyError(f"{where}: missing required key {key!r}")
    where = f"rule {raw['id']!r}"

    try:
        rtype = RuleType(raw["type"])
    except ValueError as exc:
        raise PolicyError(f"{where}: unknown type {raw['type']!r}") from exc
    try:
        severity = Severity(raw["severity"])
    except ValueError as exc:
        raise PolicyError(f"{where}: unknown severity {raw['severity']!r}") from exc

    hint = (raw.get("semantic_hint") or "").strip()
    if not hint:
        raise PolicyError(
            f"{where}: semantic_hint is required. The judge tier needs it, and a "
            "rule with no human-readable intent cannot be reviewed."
        )

    common = dict(
        id=raw["id"],
        description=(raw.get("description") or "").strip(),
        type=rtype,
        severity=severity,
        semantic_hint=hint,
    )

    if rtype in (RuleType.REQUIRED_PHRASE, RuleType.FORBIDDEN_CLAIM):
        if "patterns" not in raw:
            raise PolicyError(f"{where}: {rtype.value} needs 'patterns'")
        matcher = _build_matcher(
            {"speaker": raw.get("speaker", "agent"), "patterns": raw["patterns"]},
            where,
        )
        window = raw.get("window") or {}
        return Rule(**common, speaker=matcher.speaker, matcher=matcher,
                    max_turn=window.get("max_turn"))

    # precondition / required_response both need trigger + requires
    for key in ("trigger", "requires"):
        if key not in raw:
            raise PolicyError(f"{where}: {rtype.value} needs {key!r}")
    return Rule(
        **common,
        trigger=_build_matcher(raw["trigger"], f"{where}.trigger"),
        requires=_build_matcher(raw["requires"], f"{where}.requires"),
    )


def load_policy(path: str | Path) -> Policy:
    path = Path(path)
    if not path.exists():
        raise PolicyError(f"policy file not found: {path}")

    # Everything below turns an operator's mistake into one readable error.
    # A policy that fails to load must say why in a sentence, not in a
    # traceback: the person fixing it is on the compliance side, not here.
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise PolicyError(f"{path}: not valid UTF-8 text ({exc})") from exc
    except OSError as exc:
        raise PolicyError(f"{path}: cannot be read ({exc})") from exc

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise PolicyError(f"{path}: not valid YAML ({exc})") from exc

    if not isinstance(data, dict):
        raise PolicyError(f"{path}: top level must be a mapping")
    if "rules" not in data or not data["rules"]:
        raise PolicyError(f"{path}: no rules defined")

    rules = tuple(_build_rule(r, i) for i, r in enumerate(data["rules"]))

    seen: set[str] = set()
    for r in rules:
        if r.id in seen:
            raise PolicyError(f"duplicate rule id {r.id!r}")
        seen.add(r.id)

    try:
        version = int(data.get("version", 1))
    except (TypeError, ValueError) as exc:
        raise PolicyError(
            f"{path}: version must be an integer, got {data.get('version')!r}"
        ) from exc

    return Policy(version=version,
                  name=str(data.get("name", path.stem)),
                  rules=rules)
