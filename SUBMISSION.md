# Problem 4 — AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Sujoy Pal
**Institution & Roll Identifier:** VIT Bhopal University | 23BHI10075
**GitHub Repository Link:** https://github.com/SujoyPal9305/yubi-challenge
**Target Commit Hash:** `d3b392a580961152765b7c408879c9921d0ecb68`
## 1. Problem Definition

Autonomous voice agents place 100,000 calls daily. A fraction breach policy: no
recording disclosure, promised returns, account data before verification,
an ignored do-not-call request. An LLM per call is accurate and
unaffordable; keyword matching is affordable and unsafe, silently passing
anything phrased unexpectedly. The problem is not detection but **knowing when
you do not know**.

## 2. Solution Approach with Usecase

A three-tier cascade. Tier 1 evaluates deterministic rules over normalised text
in microseconds. What it cannot settle escalates to tier 2, a judge returning a
confidence; below 0.72 it goes to tier 3, a human queue.

The governing decision: **positive lexical evidence is confident, absence is
not.** A match proves the agent said something; a non-match proves only that our
patterns did not recognise it — an unanticipated paraphrase is indistinguishable
from a genuine omission. Presence settles at tier 1; absence escalates.

**Trade-off:** 37.5% of calls reach a human — high, and deliberate. Letting tier
1 assert absence would shrink the queue but turn unknowns into silent passes on
critical rules. Zero silent misses was the objective.

## 3. User Interface Design

CLI (`make run`): a per-rule report plus JSON-lines verdicts carrying findings,
severity, confidence, settling tier and a span citing the offending text.

## 4. System Architecture & Technical Approach

The policy is **data** (`default_policy.yaml`), not code: four rule types —
`required_phrase`, `forbidden_claim`, `precondition` (X requires Y earlier) and
`required_response` (X requires Y later). Adding a rule needs
no code change; the loader rejects unmatchable rules.

Normalisation folds spacing, hyphenation, capitals and digit substitution into
one form; an index map preserves offsets so citations quote real text. Frozen
dataclasses with sorted serialisation give byte-stable output. The judge is an
interface: offline and deterministic by default, with an LLM adapter behind one
env var.

## 5. Invariants, Concurrency & Edge Conditions

Seven invariants, each a test: one verdict per call; every span resolves to its
evidence; byte-identical output for identical input; **a critical finding is
never PASS and always reaches a human, whatever the confidence**; the judge runs
only on uncertain rules; any finding means not PASS; worker count changes
nothing. I4 is tested against a deliberately overconfident stub judge, so
severity beating confidence is a pipeline property, not a cooperative model's.

The transcript is attacker-controlled. Four injection styles are tested both
ways: they can neither suppress nor manufacture a finding, and a reply naming the
wrong rule is **discarded in code**, escalating the call. 85 tests also cover
obfuscation, 800-turn calls, empty transcripts, malformed policies and a judge
that throws — every failure path degrades toward the human queue, never PASS.

## 6. Empirical Benchmarks & Performance Metrics

640 synthetic calls/pool, offline judge, single thread, Python 3.12.

| | A | held-out B |
|---|---|---|
| macro F1 | 0.999 | 0.987 |
| **silent misses** | **0 / 600** | **0 / 600** |
| judge rate | 9.9% | 9.8% |
| human queue | 37.5% | 40.2% |

Pool B uses independently written phrasings; the +0.012 drop is small and
non-zero. Labels derive from call composition, not text, so they cannot agree
with a detector bug. Throughput ≈800 calls/sec single-threaded, ~690× the
requirement; latency p50/p95/p99 ≈ 0.4/3.6/5.5 ms.

## 7. Trade-Off Analysis & Scalability Limits

Cost versus certainty, as in §2. Rules-as-data limits expressiveness, keeping
policy reviewable by compliance staff.

At 10× the bottleneck is tier 2: judge calls are network-bound; tier 1 is
CPU-bound and shardable. Remediation: queue tier-2 work asynchronously, batch by
rule, cache opinions keyed by (rule, normalised turn). The human queue is the
real ceiling, reduced by promoting recurring escalations into patterns.

## 8. AI Assistance Audit Log

**AI tooling:** Claude (Anthropic), a pair-programming assistant for code
and documentation. No other LLM engines or AI utilities.

**Flawed logic it produced.** The judge's fuzzy matcher stripped regex
metacharacters, so `(speak|talk)toa?(human|person)` flattened to
`speaktalktoahumanperson`, which nothing matches. It reported those rules
"not engaged" and silently passed violations.

**Diagnosis.** Per-rule recall was exactly 0.000 on alternation-heavy rules,
1.000 on simple. A clean zero is a plumbing fault, not a modelling one.

**Fix.** Anchor on per-alternative literals, not the flattened pattern. Silent
misses 48 → 13 → 0 after a related digit-folding defect, both found by
measurement rather than code review; ARCHITECTURE.md §15–16 records all seven.

**The same fault twice.** Anchors were still harvested as raw literal runs, so
`investment`, a fragment of `riskfree(returns?|investment)?`, could alone
confirm a critical violation or satisfy an unmet obligation. Found by conversing
with the system; the benchmark never did. Fixed by expanding alternations into
whole literals; held-out F1 0.978 → 0.987.
