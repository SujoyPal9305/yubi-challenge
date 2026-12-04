# Problem 4 — AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Sujoy Pal
**Institution & Roll Identifier:** VIT Bhopal University | 23BHI10075
**GitHub Repository Link:** https://github.com/SujoyPal9305/yubi-challenge
**Target Commit Hash:** `a91c3514d302fde440f6e94151a393d76bedf23b`

## 1. Problem Definition

Autonomous voice agents place 100,000 calls a day. A fraction breach policy —
no recording disclosure, promised returns, account data before identity
verification, an ignored do-not-call request. Judging every call with a language
model is accurate and unaffordable; keyword matching is affordable and unsafe,
silently passing anything phrased unexpectedly. The problem is not detection but
**knowing when you do not know**.

## 2. Solution Approach

A three-tier cascade. Tier 1 evaluates deterministic rules over normalised text in
microseconds. What it cannot settle escalates to tier 2, a judge returning a
confidence. Below 0.72 the call goes to tier 3, a human queue.

The governing decision: **positive lexical evidence is confident, absence is
not.** A pattern match proves the agent said something. No match proves only
that our patterns did not recognise it — an unanticipated paraphrase is
indistinguishable from a genuine omission. So presence settles at tier 1 for
free and absence always escalates. Tier 1 never guesses.

**Trade-off:** 37.5% of calls reach a human. That is high, and deliberate. The
alternative — letting tier 1 assert absence — would cut the queue but convert
unknowns into silent passes on critical rules. I optimised for zero silent
misses, not for a low queue.

## 3. Interface

CLI (`make run`) emitting a per-rule report plus JSON-lines verdicts carrying
findings, severity, confidence, settling tier, and a span citing the offending
text. The human queue consumes the same records.

## 4. System Architecture

The policy is **data** (`default_policy.yaml`), not code: four rule types —
`required_phrase`, `forbidden_claim`, `precondition` (X requires Y earlier),
`required_response` (caller does X, agent must do Y later). Adding a rule needs no
code change; the loader rejects rules that could never match.

Normalisation folds spacing, hyphenation, capitals and digit substitution into one
form while an index map preserves offsets to the original — without it, citations
would point at text never said. Frozen dataclasses with sorted serialisation give
byte-stable output. The judge is an interface: offline deterministic by default,
so the container needs no API key, with an LLM adapter behind one env var.

## 5. Invariants, Concurrency, Edge Conditions

Seven invariants, each a test: one verdict per call; every span resolves to its
evidence; byte-identical output for identical input; **any critical finding is
never PASS and always reaches a human, whatever the confidence**; the judge runs
only on uncertain rules; any finding means not PASS; worker count changes
nothing. I4 is tested against a deliberately overconfident stub judge, so
severity beating confidence is a property of the pipeline, not of a cooperative
model.

The transcript is attacker-controlled. Four prompt-injection styles are tested
both ways — they cannot suppress a real finding, nor manufacture one. The
load-bearing defence: a judge reply naming the wrong rule is **discarded in code**
and the call escalates. Also covered: cross-turn violations, obfuscation,
800-turn calls, empty transcripts.

## 6. Empirical Benchmarks

640 calls per pool, offline judge, single thread, Python 3.12.

| | pool A | held-out pool B |
|---|---|---|
| macro F1 | 0.999 | 0.978 |
| **silent misses** | **0 / 600** | **0 / 600** |
| judge invocation rate | 9.9% | 9.8% |
| human queue | 37.5% | 39.1% |

Pool B uses independently written phrasings; the +0.021 drop is small and
non-zero. Labels derive from call composition, not text, so they cannot agree with
a detector bug. Throughput 848 calls/sec single-threaded — 733× the requirement.
Latency p50/p95/p99 = 0.39/3.42/5.50 ms.

## 7. Trade-Offs & Scalability

Cost versus certainty, as above. Rules-as-data limits expressiveness, which is the
point — policy stays reviewable by compliance staff.

At 10× the bottleneck is tier 2: judge calls are network-bound, while tier 1 is
CPU-bound and shardable by call. Remediation: queue tier-2 work asynchronously,
batch by rule, and cache opinions keyed by (rule, normalised turn) — scripted
phrasings repeat, so the hit rate is high. The human queue is the real ceiling,
reduced by promoting recurring escalations into policy patterns.

## 8. AI Assistance Audit Log

Built with Claude (Anthropic) as a pair-programming assistant.

**Flawed logic it produced, which I caught:** the judge's fuzzy matcher built its
comparison string by stripping regex metacharacters, so
`(speak|talk)toa?(human|person)` flattened to `speaktalktoahumanperson` — a
string no transcript can match. The judge therefore found nothing and reported
rules as "not engaged", silently passing real violations. Diagnosis: per-rule
recall sat at 0.000 for exactly the alternation-heavy rules while simple ones
scored 1.000. Fix: match per-alternative literal anchors instead of the
flattened pattern. Silent misses fell 48 → 13.

**Second bug, same root cause — trusting code that reads correctly:** confusable
folding mapped `3→e, 1→i, 0→o`, so "31,000" became letters and the policy's
`[0-9]` could never fire. Fix: fold only between two alphabetic characters *in the
original string*. Silent misses 13 → 0. Both found by measurement, not reading.
