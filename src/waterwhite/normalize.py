"""Fixed normalisation, sanitizer and 128-bit fingerprint.

Section 3.1 (Decision 11): a 128-bit BLAKE2b hash (16-byte digest) of a
record's text after one fixed normalisation, the pipeline's own sanitizer where
it has one. Section 5.2: sanitizer with skips. Store locators, fingerprints and
edges, never record text (3.1).
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass

SANITIZER_VERSION = "ww-sanitize-1"


_ASCII_CONTROL_TABLE = str.maketrans({
    **{i: (" " if i in (9, 10) else None) for i in range(32)},
    127: None,
})


def normalise_text(text: str) -> str:
    """The fixed normalisation used before fingerprinting.

    The pipeline sanitizer (ww-sanitize-1) removes Unicode control characters
    (category Cc) except newline and tab, turns other whitespace runs into a
    single space, and strips the ends.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if text.isascii():
        # Fast path with identical semantics for ASCII: \n and \t become
        # spaces, other C0 controls and DEL are removed, whitespace collapses.
        # A string of printable ASCII with no leading/trailing/multiple spaces
        # is already normalised, avoiding split/join allocation on large inputs.
        if (text.isprintable() and not text.startswith(" ")
                and not text.endswith(" ") and "  " not in text):
            return text
        joined = text.translate(_ASCII_CONTROL_TABLE)
        return " ".join(joined.split())
    out = []
    for ch in text:
        if ch in ("\n", "\t"):
            out.append(" ")
        elif unicodedata.category(ch) in ("Cc", "Cf"):
            continue
        else:
            out.append(ch)
    joined = "".join(out)
    return " ".join(joined.split())


def fingerprint(text: str) -> str:
    """128-bit BLAKE2b digest (hex) of the normalised text (Decision 11)."""
    norm = normalise_text(text)
    return hashlib.blake2b(norm.encode("utf-8"), digest_size=16).hexdigest()


def fingerprint_raw(norm_text: str) -> str:
    """Fingerprint bytes already normalised (no second normalisation)."""
    return hashlib.blake2b(norm_text.encode("utf-8"), digest_size=16).hexdigest()


@dataclass
class SanitizeResult:
    ok: bool
    text: str | None
    reason: str | None  # unparseable, empty, or None
    record_id: str | None = None


def sanitize_jsonl_line(line: str, *, version: str = SANITIZER_VERSION) -> SanitizeResult:
    """The pipeline's deterministic sanitizer for one JSONL line (3.3, 5.2).

    Parses the JSON, normalises the text field, and reports unparseable or
    empty lines as drops with their reason. Version is recorded so the step can
    be re-run to recover links (F8, 3.3).
    """
    if version != SANITIZER_VERSION:
        raise ValueError(f"unknown sanitizer version: {version}")
    raw = line.rstrip("\n")
    if not raw.strip():
        return SanitizeResult(False, None, "empty")
    try:
        obj = json.loads(raw)
    except Exception:
        return SanitizeResult(False, None, "unparseable")
    if not isinstance(obj, dict) or "text" not in obj:
        return SanitizeResult(False, None, "unparseable")
    text = normalise_text(str(obj.get("text", "")))
    if not text:
        return SanitizeResult(False, None, "empty", record_id=obj.get("id"))
    return SanitizeResult(True, text, None, record_id=obj.get("id"))
