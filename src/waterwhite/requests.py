"""Requests (Section 2.3): withdrawal, unsupported requests and extension off-state.

Core first build only (Section 1.4): content ban and flagged-record requests are
refused with a named error; published models answer "not covered", "not
registered"; exposure counts are not reported; adapters are not read.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .errors import (ExtensionOffError, RecordNotInSourceError,
                     SourceNotRegisteredError, UnsupportedFormatError,
                     UnsupportedSelectorError)
from .store import Store


@dataclass
class ExtensionConfig:
    content_ban: bool = False
    flagged_records: bool = False
    published_models: bool = False
    exposure_counts: bool = False
    adapters: bool = False
    generating_model_rule: bool = False

    def require(self, name: str):
        if not getattr(self, name):
            raise ExtensionOffError(
                f"extension {name!r} is off (Section 1.4, Decision 30); request refused",
                code="extension_off",
                details={"extension": name},
            )


@dataclass
class WithdrawRequest:
    kind: str = "withdraw"
    source_name: str = ""
    member_names: list[str] = field(default_factory=list)
    members: list[dict] = field(default_factory=list)
    selector: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "source": self.source_name,
            "members": self.member_names,
            "selector": self.selector,
        }

    def source_contains(self, occurrence: dict) -> str | None:
        """Return member name if this occurrence is one of the requested
        source's own registered records (Section 2.3, Decision 24)."""
        aid = occurrence["artifact_id"]
        loc = occurrence["locator"]
        for m in self.members:
            if m["artifact_id"] != aid:
                continue
            if m.get("locators") is not None:
                if loc not in m["locators"]:
                    continue
            prefix = m.get("locator_prefix") or ""
            if prefix and not loc.startswith(prefix):
                continue
            return m["name"]
        return None


def parse_selector(selector: str | None) -> dict:
    """Parse supported selectors.  Anything else is refused with a named error
    before any answer (2.3, L7)."""
    if not selector:
        return {}
    # Metadata prefix selectors (such as a URL prefix) are unsupported (L7).
    if ":" in selector and not selector.startswith(("file:", "folder:", "member:", "list:")):
        raise UnsupportedSelectorError(
            f"unsupported selector: {selector!r} (metadata selectors are not read, L7)",
            code="unsupported_selector",
        )
    if selector.startswith("member:"):
        return {"member": selector.split(":", 1)[1]}
    if selector.startswith(("file:", "folder:")):
        kind, val = selector.split(":", 1)
        return {kind: val}
    if selector.startswith("list:"):
        raw = selector.split(":", 1)[1]
        if not raw.strip():
            raise UnsupportedSelectorError(
                f"empty list selector: {selector!r}", code="unsupported_selector")
        try:
            locs = json.loads(raw)
        except Exception:
            locs = [x for x in raw.split(",") if x]
        if not isinstance(locs, list) or not locs:
            raise UnsupportedSelectorError(
                f"empty or invalid list selector: {selector!r}",
                code="unsupported_selector")
        if not all(isinstance(x, str) and x for x in locs):
            raise UnsupportedSelectorError(
                f"invalid list selector entries: {selector!r}",
                code="unsupported_selector")
        return {"list": locs}
    raise UnsupportedSelectorError(
        f"unsupported selector: {selector!r}", code="unsupported_selector"
    )


def check_format(path: str) -> None:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix not in (".jsonl", ".bin", ".idx", ".json"):
        raise UnsupportedFormatError(
            f"unsupported corpus format: {suffix or p.name} (only JSONL and Megatron binary shards are read, L7)",
            code="unsupported_format",
        )


def make_withdraw_request(store: Store, source_name: str,
                          selector: str | None = None) -> WithdrawRequest:
    sel = parse_selector(selector)
    members = store.get_source_members(source_name)
    if not members:
        raise SourceNotRegisteredError(
            f"source not registered: {source_name!r} has no registered member",
            code="source_not_registered",
        )
    def member_locators(m: dict) -> set[str]:
        """Locators actually belonging to this member: occurrences of its
        artifact narrowed by the member's declared locator subset and prefix
        (never the union of all artifact occurrences)."""
        aid = m.get("artifact_id")
        if not aid or not store.get_artifact(aid):
            return set()
        locs = {o["locator"] for o in store.get_occurrences(aid)}
        declared = m.get("locators")
        if declared is not None:
            locs &= set(declared)
        prefix = m.get("locator_prefix") or ""
        if prefix:
            locs = {loc for loc in locs if loc.startswith(prefix)}
        return locs

    # Narrow members by selector (member/file/folder/list).  A selector naming
    # a file/folder narrows locators; a list names specific records.  Selectors
    # are validated against the source's registered records; a nonexistent
    # locator is refused before any answer rather than yielding absence.
    selected = members
    if "member" in sel:
        selected = [m for m in members if m["name"] == sel["member"]]
        if not selected:
            raise SourceNotRegisteredError(
                f"source member not registered: {sel['member']!r}",
                code="source_not_registered",
            )
    elif "file" in sel or "folder" in sel:
        key = sel.get("file") or sel.get("folder")
        narrowed = []
        for m in members:
            matching = sorted(loc for loc in member_locators(m)
                              if loc.startswith(key))
            if matching:
                # Keep the exact matching record set; do not broaden the
                # member's declared subset/prefix to the selector key.
                narrowed.append({**m, "locators": matching})
        if not narrowed:
            raise RecordNotInSourceError(
                f"record not in source: {key}: the store holds no such file or folder record",
                code="record_not_in_source",
                details={"source": source_name, "selector": key},
            )
        selected = narrowed
    if "list" in sel:
        locs = sel["list"]
        if not isinstance(locs, list):
            raise UnsupportedSelectorError(
                f"unsupported selector: {selector!r}", code="unsupported_selector"
            )
        allowed = set()
        for m in members:
            allowed.update(member_locators(m))
        for loc in locs:
            if loc not in allowed:
                raise RecordNotInSourceError(
                    f"record not in source: {loc}: the store holds no such record",
                    code="record_not_in_source",
                    details={"source": source_name, "locator": loc},
                )
        selected = []
        for m in members:
            m_locs = member_locators(m)
            mine = list(dict.fromkeys(loc for loc in locs if loc in m_locs))
            if mine:
                selected.append({**m, "locators": mine})
    req = WithdrawRequest(
        source_name=source_name,
        members=[dict(m) for m in selected],
        member_names=[m["name"] for m in selected],
        selector=sel,
    )
    return req


def refuse_ban(ext: ExtensionConfig) -> None:
    ext.require("content_ban")


def refuse_flagged(ext: ExtensionConfig) -> None:
    ext.require("flagged_records")
