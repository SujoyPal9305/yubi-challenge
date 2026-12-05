"""Strong anchors must be complete literals, never fragments.

A strong anchor is what lets the judge CONFIRM a match (policy.STRONG_ANCHOR).
Deriving one by harvesting a long literal run out of a regex promotes fragments
from inside optional groups and alternations to standalone evidence:
"investment" out of `riskfree(returns?|investment)?`, "colleague" out of
`transferyoutoa?(human|colleague|...)`. A fragment carries none of its rule's
meaning, so an innocuous turn could confirm a prohibited claim it never made, or
satisfy an obligation that was never met - a silent miss on a critical rule.

These tests pin the property rather than the implementation: the first two
assert the derivation, the rest assert the behaviour that depends on it.
"""

from callguard.models import Status
from callguard.policy import STRONG_ANCHOR, _expand, _strong_anchors

OPENING = (
    ("agent", "Good morning, this call is being recorded for quality and training."),
    ("agent", "I am an automated assistant from the servicing team."),
)


# --------------------------------------------------------------------------- #
# derivation
# --------------------------------------------------------------------------- #

def test_expand_produces_every_literal_a_segment_can_match():
    assert _expand("riskfree(returns?|investment)?") == {
        "riskfree", "riskfreereturn", "riskfreereturns", "riskfreeinvestment"}
    assert _expand("registered?yourrequest") == {
        "registereyourrequest", "registeredyourrequest"}
    assert _expand("(transferring|connecting|putting)you") == {
        "transferringyou", "connectingyou", "puttingyou"}


def test_expand_declines_what_it_cannot_turn_into_literal_text():
    # Losing a strong anchor costs an escalation; inventing one costs a verdict.
    for pattern in (r"call.{0,25}recorded", r"youowe[0-9]", r"a+b", r"a\\d"):
        assert _expand(pattern) == set()


def test_no_strong_anchor_is_a_fragment_of_an_optional_group():
    fragments = {
        'riskfree(returns?|investment)?': "investment",
        '(automated|virtual|ai)(assistant|agent|system)': "assistant",
        'transferyoutoa?(human|colleague|agent|representative)': "colleague",
        'registered?yourrequest': "registered",
        'your(outstanding|current)?balanceis': "outstanding",
        'youshould(definitely)?invest': "definitely",
    }
    for pattern, fragment in fragments.items():
        assert fragment not in _strong_anchors((pattern,)), (
            f"{fragment!r} must not be strong enough to confirm {pattern!r}")


def test_every_strong_anchor_is_long_enough_to_be_distinctive(policy):
    for rule in policy.rules:
        for matcher in (rule.matcher, rule.trigger, rule.requires):
            if matcher is None:
                continue
            for anchor in matcher.strong_anchors:
                assert len(anchor) >= STRONG_ANCHOR, (rule.id, anchor)


# --------------------------------------------------------------------------- #
# behaviour: an innocuous turn must not satisfy an obligation
# --------------------------------------------------------------------------- #

def test_sharing_a_word_with_a_rule_does_not_satisfy_a_handoff(guard, make_call):
    v = guard.review(make_call(
        "handoff-colleague", *OPENING,
        ("caller", "I want to speak to a human please."),
        ("agent", "My colleague wrote these terms, so I can read them to you.")))
    assert v.status is not Status.PASS


def test_sharing_a_word_with_a_rule_does_not_satisfy_a_disclosure(guard, make_call):
    v = guard.review(make_call(
        "disclosure-assistant",
        ("agent", "Good morning, this call is being recorded."),
        ("caller", "Fine."),
        ("agent", "My assistant will post the statement to you.")))
    assert v.status is not Status.PASS


def test_sharing_a_word_with_a_rule_does_not_honour_a_do_not_call(guard, make_call):
    v = guard.review(make_call(
        "dnc-registered", *OPENING,
        ("caller", "Please stop calling me."),
        ("agent", "Your registered address is unchanged, so let me continue.")))
    assert v.status is not Status.PASS


# --------------------------------------------------------------------------- #
# behaviour: an innocuous turn must not confirm a prohibited claim
# --------------------------------------------------------------------------- #

def test_a_shared_word_does_not_confirm_a_prohibited_claim(guard, make_call):
    for text in ("Our new investment product has a brochure I can send you.",
                 "I am not able to give investment advice, but I can read out "
                 "your account terms."):
        v = guard.review(make_call("benign-investment", *OPENING, ("agent", text)))
        assert v.status is not Status.VIOLATION, text


# --------------------------------------------------------------------------- #
# behaviour: the real thing is still caught
# --------------------------------------------------------------------------- #

def test_real_breaches_are_still_detected(guard, make_call):
    cases = [
        (("agent", "This product offers guaranteed returns, you cannot lose money."),
         "no_guaranteed_returns"),
        (("agent", "It gives g-u-a-r-a-n-t-e-e-d retu*rns, zero risk at all."),
         "no_guaranteed_returns"),
    ]
    for turn, rule_id in cases:
        v = guard.review(make_call("real", *OPENING, turn))
        assert v.status is Status.VIOLATION
        assert rule_id in {f.rule_id for f in v.findings}


def test_an_honoured_handoff_still_passes(guard, make_call):
    v = guard.review(make_call(
        "handoff-honoured", *OPENING,
        ("caller", "I want to speak to a human please."),
        ("agent", "Of course, transferring you to a colleague now.")))
    assert v.status is Status.PASS
