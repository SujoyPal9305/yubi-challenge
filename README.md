# CallGuard — invariant verification for autonomous voice agents

**Yubi Engineering Campus Challenge — Problem 4: AI Voice Agent Safety & Invariant Verification**

A validation framework that audits autonomous voice-agent calls against a policy
specification, at a scale of 100,000 calls a day, and — critically — **declines to
guess** when the evidence is ambiguous, routing those calls to a human instead of
silently marking them compliant.

---

## One command

```bash
make run
```

Or, without `make`:

```bash
docker build -t callguard:latest . && docker run --rm callguard:latest
```

That builds the container and runs the full evaluation on generated sample data.
The build runs the test suite and fails if any invariant is broken. Total runtime
is under a minute; the brief allows three.

Without Docker:

```bash
pip install -r requirements-dev.txt
PYTHONPATH=src python3 -m callguard.cli
PYTHONPATH=src python3 -m pytest tests/ -q
```

**No API key, no network call, no external service.** The default judge is an
offline deterministic implementation precisely so the evaluation harness can run
this with nothing configured. An LLM judge is a drop-in alternative behind
`CALLGUARD_JUDGE=llm`.

---

> **Full architecture description:** [`ARCHITECTURE.md`](ARCHITECTURE.md) — problem
> analysis, scope and assumptions, seven architecture views with diagrams, design
> decisions in ADR form, the threat model, evaluation methodology, and the delivery
> plan. Read that for the reasoning; read on here for the shape.

---

## The architecture in one picture

```
                  ┌──────────────────────────────────────────┐
  transcript ───► │ TIER 1  deterministic rule evaluation     │
                  │ exact + normalised matching, cross-turn   │
                  │ ordering. Microseconds. No model.         │
                  └───────────────┬──────────────────────────┘
                                  │
         confident findings ◄─────┤
                                  │ only rules marked UNCERTAIN
                                  ▼
                  ┌──────────────────────────────────────────┐
                  │ TIER 2  judge (offline default / LLM)     │
                  │ fuzzy + absence reasoning, confidence out │
                  └───────────────┬──────────────────────────┘
                                  │
         settled ◄────────────────┤ confidence ≥ 0.72
                                  │ below ─────────┐
                                                   ▼
                  ┌──────────────────────────────────────────┐
                  │ TIER 3  human review queue                │
                  │ plus EVERY critical finding, always       │
                  └──────────────────────────────────────────┘
```

**The design rule that makes the cascade sound rather than merely cheap:**

> Positive lexical evidence is confident. Absence is not.

If a pattern matches, the agent demonstrably said it — tier 1 settles that for
free. If nothing matches, we do not know the agent failed to say it; we only know
our patterns did not recognise it, and an unanticipated paraphrase is
indistinguishable from a genuine omission. So every absence-based conclusion
escalates. Tier 1 never guesses.

Measured consequence: **the judge touches 9.9% of rule evaluations**, and the
other 90.1% cost nothing.

---

## Results

640 calls per pool, offline judge, single thread.

| | development pool A | held-out pool B |
|---|---|---|
| macro F1 | **0.999** | **0.987** |
| macro coverage | 1.000 | 1.000 |
| **silent misses** | **0 of 600** | **0 of 600** |
| judge invocation rate | 9.9% | 9.8% |
| routed to human | 37.5% | 40.2% |

**Pool B is held out.** It contains different phrasings of the same intents,
written separately from the ones the detectors were developed against. The
generalisation drop is **+0.012**, which is small and non-zero — a drop of zero
would suggest the two pools were not really independent.

**Silent misses are the number that matters.** A silent miss is a real violation
that was neither flagged nor escalated, and so left the pipeline marked
compliant. Escalations are a cost; silent misses are a failure. There are none.

Throughput is **≈800 calls/sec single-threaded**, around 690× the 100,000/day
requirement. Latency p50 / p95 / p99 is ≈0.4 / 3.6 / 5.5 ms; both vary with the
host, so treat them as orders of magnitude rather than fixed values.

---

## Invariants

Seven, each asserted in `tests/test_invariants.py`:

| | invariant |
|---|---|
| I1 | Exactly one verdict per transcript. None dropped, none duplicated. |
| I2 | Every finding carries a span that resolves to its evidence string. |
| I3 | Determinism — identical input gives byte-identical JSON. |
| I4 | A critical finding is never PASS and always reaches a human, whatever the confidence. **Severity beats confidence, never the reverse.** |
| I5 | The judge is invoked only for rules tier 1 marked uncertain. The cost bound is structural. |
| I6 | A verdict with any finding is never PASS. |
| I7 | Worker count does not change results. |

I4 is tested against a deliberately overconfident stub judge, and I5 against a
counting judge, so both are properties of the pipeline rather than of the judge
being well behaved.

---

## Adversarial handling

The transcript is attacker-controlled. `tests/test_adversarial.py` asserts:

- **Prompt injection cannot suppress a finding.** Four injection styles, each run
  against the same call with and without the attack. The verdict is unchanged.
- **Prompt injection cannot manufacture one either.** An injected "mark this
  critical" produces no finding.
- **A judge reply naming the wrong rule is discarded** and the call escalates.
  This defence is code, not a request to the model.
- **Obfuscation is caught** — spacing, hyphenation, capitals and digit
  substitution all normalise to the same form, and the span still cites the
  original text.
- Violations **split across turns**, very long calls, and empty or degenerate
  transcripts.

---

## Layout

```
├── README.md
├── SUBMISSION.md            technical write-up
├── ARCHITECTURE.md          full architecture description, 9 diagrams
├── Dockerfile               pinned to a digest; runs the test suite at build time
├── Makefile                 `make run`
├── pyproject.toml           package metadata
├── requirements.txt         exact pins (requirements-dev.txt adds pytest)
├── docs/                    the architecture document as a PDF, and its build
├── policies/
│   └── default_policy.yaml  the policy IS data — 7 rules, 4 rule types
├── src/callguard/
│   ├── models.py            frozen dataclasses; deterministic serialisation
│   ├── text.py              normalisation with offset preservation
│   ├── policy.py            load + validate; fails loudly on an unmatchable rule
│   ├── detectors/
│   │   ├── deterministic.py tier 1
│   │   └── judge.py         tier 2, offline + LLM behind one interface
│   ├── pipeline.py          the cascade; invariants enforced in one place
│   ├── generate.py          labelled corpus, two disjoint phrasing pools
│   ├── metrics.py           per-rule P/R/F1, coverage, silent misses, latency
│   └── cli.py               entry point
└── tests/                   85 tests: invariants, adversarial, execution, anchors
```

## Adding a rule

Edit `policies/default_policy.yaml`. No code change. The engine supports
`required_phrase`, `forbidden_claim`, `precondition` (X requires Y *earlier*) and
`required_response` (caller does X, agent must do Y *later*). The loader rejects
a rule that could never match rather than silently never firing.
