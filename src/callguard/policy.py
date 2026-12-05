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


# A segment ends at anything we cannot turn into literal text.
_SEGMENT_BREAK = re.compile(r"\.\{\d+,\d+\}|\[[^\]]*\]|\\.|\.")


def _expand(segment: str) -> set[str]:
    """Every literal string a simple regex segment can produce.

    Returns an empty set for anything outside the small grammar below, because
    losing a strong anchor costs an escalation while inventing one costs a wrong
    verdict. Handles: literals, (a|b|c), a trailing ? on a group or a character,
    and {m,n} on a character.
    """
    out: set[str] = {""}
    budget = 512            # a policy cannot make load time explode
    i = 0
    while i < len(segment):
        c = segment[i]

        if c == "(":
            depth, j = 1, i + 1
            while j < len(segment) and depth:
                if segment[j] == "(":
                    depth += 1
                elif segment[j] == ")":
                    depth -= 1
                j += 1
            if depth:
                return set()                       # unbalanced; give up
            inner = segment[i + 1:j - 1]
            if "(" in inner:
                return set()                       # nested groups: out of scope
            choices: set[str] = set()
            for alt in inner.split("|"):
                sub = _expand(alt)
                if not sub:
                    return set()
                choices |= sub
            optional = j < len(segment) and segment[j] == "?"
            if optional:
                choices.add("")
                j += 1
            out = {a + b for a in out for b in choices}
            if len(out) > budget:
                return set()
            i = j
            continue

        if not c.isalnum():
            return set()                           # any other metacharacter

        nxt = segment[i + 1] if i + 1 < len(segment) else ""
        if nxt == "?":
            out = {a + c for a in out} | out
            i += 2
            continue
        if nxt == "{":
            close = segment.find("}", i)
            if close < 0:
                return set()
            lo, _, hi = segment[i + 2:close].partition(",")
            try:
                lo_n, hi_n = int(lo), int(hi or lo)
            except ValueError:
                return set()
            if hi_n > 4:
                return set()                       # not a literal repetition
            out = {a + c * k for a in out for k in range(lo_n, hi_n + 1)}
            if len(out) > budget:
                return set()
            i = close + 1
            continue

        out = {a + c for a in out}
        i += 1

    return out


def _strong_anchors(raw_patterns: tuple[str, ...]) -> tuple[str, ...]:
    """Literals long enough for the judge to CONFIRM a match on.

    A strong anchor must be a complete expansion of a literal segment, never a
    run harvested from inside it. Harvesting promoted fragments out of optional
    groups - "investment" out of "riskfree(returns?|investment)?", "colleague"
    out of "transferyoutoa?(human|colleague|...)" - and a fragment carries none
    of its rule's meaning, so an innocuous turn could confirm a prohibited claim
    or satisfy an obligation that was never met.
    """
    out: set[str] = set()
    for p in raw_patterns:
        for segment in _SEGMENT_BREAK.split(p):
            if not segment:
                continue
            out.update(s for s in _expand(segment) if len(s) >= STRONG_ANCHOR)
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
                   strong_anchors=_strong_anchors(raw))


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
