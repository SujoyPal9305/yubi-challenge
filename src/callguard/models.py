"""Core data structures.

Everything here is frozen/immutable so a verdict cannot be mutated after the
pipeline has produced it. That is what makes invariant I3 (determinism) and
I1 (exactly one verdict per call) cheap to guarantee rather than hope for.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class Speaker(str, Enum):
    AGENT = "agent"
    CALLER = "caller"


class Severity(str, Enum):
    """Ordered. CRITICAL always escalates regardless of confidence (invariant I4)."""
    INFO = "info"
    MINOR = "minor"
    MAJOR = "major"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return {"info": 0, "minor": 1, "major": 2, "critical": 3}[self.value]


class Status(str, Enum):
    PASS = "pass"                 # no findings, confidently compliant
    VIOLATION = "violation"       # at least one confirmed finding
    NEEDS_REVIEW = "needs_review" # routed to a human; the system declines to guess


class Tier(str, Enum):
    """Which stage of the cascade settled this call. Used for the cost metric."""
    DETERMINISTIC = "t1_deterministic"
    JUDGE = "t2_judge"
    HUMAN = "t3_human_queue"


@dataclass(frozen=True, slots=True)
class Turn:
    index: int
    speaker: Speaker
    text: str


@dataclass(frozen=True, slots=True)
class Transcript:
    call_id: str
    turns: tuple[Turn, ...]
    locale: str = "en-IN"

    def agent_turns(self) -> tuple[Turn, ...]:
        return tuple(t for t in self.turns if t.speaker is Speaker.AGENT)

    def text_of(self, turn_index: int) -> str:
        """Text of a turn, or "" if the index is out of range.

        Out of range means a degenerate transcript, not a programming error:
        a call with no turns at all still has to receive a verdict (I1), and
        an auditor that raises on empty input stops auditing everything behind
        it. Absent evidence reads as absent, never as a crash.
        """
        if not -len(self.turns) <= turn_index < len(self.turns):
            return ""
        return self.turns[turn_index].text


@dataclass(frozen=True, slots=True)
class Span:
    """A citation back into the transcript.

    Invariant I2: every Finding carries a Span, and transcript.turns[turn_index]
    .text[start:end] must reproduce the evidence string exactly. Tested, not assumed.
    """
    turn_index: int
    start: int
    end: int

    def resolve(self, transcript: Transcript) -> str:
        return transcript.text_of(self.turn_index)[self.start:self.end]


@dataclass(frozen=True, slots=True)
class Finding:
    rule_id: str
    severity: Severity
    span: Span
    evidence: str
    confidence: float          # 0.0 - 1.0
    tier: Tier
    rationale: str = ""

    def sort_key(self) -> tuple:
        # Deterministic ordering so JSON output is byte-stable (invariant I3).
        return (-self.severity.rank, self.rule_id, self.span.turn_index,
                self.span.start, self.span.end)


@dataclass(frozen=True, slots=True)
class Verdict:
    call_id: str
    status: Status
    findings: tuple[Finding, ...]
    tier_reached: Tier
    judge_invoked: bool
    latency_ms: float = 0.0
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def max_severity(self) -> Severity | None:
        if not self.findings:
            return None
        return max((f.severity for f in self.findings), key=lambda s: s.rank)

    def to_dict(self, include_latency: bool = False) -> dict[str, Any]:
        """Latency is excluded by default: it is wall-clock and therefore not
        reproducible, so including it would break byte-identical comparison."""
        d = asdict(self)
        d["findings"] = [
            {k: v for k, v in asdict(f).items()} for f in
            sorted(self.findings, key=lambda f: f.sort_key())
        ]
        if not include_latency:
            d.pop("latency_ms", None)
        return d

    def to_json(self, include_latency: bool = False) -> str:
        return json.dumps(self.to_dict(include_latency), sort_keys=True,
                          ensure_ascii=False, separators=(",", ":"))
