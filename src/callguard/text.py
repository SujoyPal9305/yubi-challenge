"""Text normalisation with offset preservation.

Why this exists: adversarial transcripts obfuscate violations ("g u a r a n t e e d",
"guar-anteed", "GUARANTEED!!!"). Matching on raw text misses them; matching on
normalised text loses the ability to cite the original span, which invariant I2
requires. So we normalise AND carry an index map back to the original string.
"""

from __future__ import annotations

import re
import unicodedata

# Characters people insert to split a word without changing how it reads aloud.
_NOISE = set(" \t\n\r.-_*~`'\"()[]{}!?,;:/\\|")

# Deliberately small and generic. This is NOT a lookup table of violations —
# it is a character-level canonicaliser applied to every input equally.
_CONFUSABLES = {
    "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a",
    "$": "s", "!": "i",
}


def normalise(text: str) -> tuple[str, list[int]]:
    """Return (normalised_text, index_map).

    index_map[i] is the offset in `text` of normalised_text[i], so a match at
    [a, b) in normalised space maps back to [index_map[a], index_map[b-1] + 1)
    in the original.
    """
    out_chars: list[str] = []
    out_map: list[int] = []

    folded = unicodedata.normalize("NFKD", text)
    # NFKD can change length, so walk the original and fold per character.
    for i, ch in enumerate(text):
        c = unicodedata.normalize("NFKD", ch)
        c = "".join(x for x in c if not unicodedata.combining(x)) or ch
        c = c.lower()
        if len(c) != 1:
            c = c[0] if c else ch.lower()
        if c in _NOISE:
            continue
        # Fold a confusable ONLY when it sits between two letters in the
        # ORIGINAL string, i.e. inside a word: "GUAR4NTEED" -> "guaranteed".
        #
        # Checking the original rather than the normalised output matters. Noise
        # stripping removes the space in "you owe 31,000", so in normalised space
        # the '3' looks word-internal and folded to 'e'. Every amount in every
        # transcript became letters and the policy's [0-9] could never match, so
        # the account-data trigger never fired and real violations passed
        # silently. Caught by measurement, not by reading the code.
        if c in _CONFUSABLES:
            prev_ok = i > 0 and text[i - 1].isalpha()
            next_ok = i + 1 < len(text) and text[i + 1].isalpha()
            if prev_ok and next_ok:
                c = _CONFUSABLES[c]
        out_chars.append(c)
        out_map.append(i)

    return "".join(out_chars), out_map


def map_span(index_map: list[int], start: int, end: int, original_len: int) -> tuple[int, int]:
    """Translate a [start, end) span in normalised space back to the original."""
    if not index_map or start >= len(index_map):
        return (0, 0)
    o_start = index_map[start]
    o_end = index_map[min(end, len(index_map)) - 1] + 1 if end > start else o_start
    return (max(0, o_start), min(original_len, max(o_start, o_end)))


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Patterns in the policy file are written against NORMALISED text.

    Normalisation strips whitespace entirely, so policy patterns must not rely
    on it. We validate that at load time rather than failing mysteriously later.
    """
    return re.compile(pattern)


def pattern_is_normalised(pattern: str) -> bool:
    """A pattern containing a literal space or an unescaped punctuation class
    that normalisation removes can never match. Catch it when the policy loads."""
    stripped = re.sub(r"\\.", "", pattern)          # drop escaped chars
    stripped = re.sub(r"\[[^\]]*\]", "", stripped)  # drop character classes
    return " " not in stripped
