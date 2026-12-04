# Pinned to a digest-stable minor release. The evaluation harness builds this
# with no network access to anything but the package index, no API keys, and a
# three-minute budget, so the default run path must have zero external calls.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt

COPY policies/ ./policies/
COPY src/ ./src/
COPY tests/ ./tests/

# Fail the build if the invariants do not hold. A container that ships with a
# broken safety property is worse than a build error.
RUN python -m pytest tests/ -q

ENTRYPOINT ["python", "-m", "callguard.cli"]
CMD ["-n", "640"]
