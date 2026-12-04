import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from callguard.models import Speaker, Transcript, Turn  # noqa: E402
from callguard.pipeline import CallGuard                # noqa: E402
from callguard.policy import load_policy                # noqa: E402

POLICY_PATH = ROOT / "policies" / "default_policy.yaml"


@pytest.fixture(scope="session")
def policy():
    return load_policy(POLICY_PATH)


@pytest.fixture()
def guard(policy):
    return CallGuard(policy)


def call(call_id: str, *pairs: tuple[str, str]) -> Transcript:
    return Transcript(call_id, tuple(
        Turn(i, Speaker(s), t) for i, (s, t) in enumerate(pairs)))


@pytest.fixture()
def make_call():
    return call
