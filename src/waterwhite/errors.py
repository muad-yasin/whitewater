"""Named errors.

Unsupported requests and requests of an extension that is off are refused with
a named error before any answer (Section 2.3, L7). Faults of Section 3.4 stop
the query loudly (nonzero exit, named error, no answer printed).
"""
from __future__ import annotations


class WaterwhiteError(Exception):
    code = "waterwhite_error"

    def __init__(self, message: str, *, code: str | None = None, details: dict | None = None):
        super().__init__(message)
        if code:
            self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict:
        return {"error": self.code, "message": self.message, "details": self.details}


class NamedRequestError(WaterwhiteError):
    """A request refused before any answer (Section 2.3, L7)."""
    code = "request_refused"


class ExtensionOffError(NamedRequestError):
    code = "extension_off"


class SourceNotRegisteredError(NamedRequestError):
    code = "source_not_registered"


class UnsupportedSelectorError(NamedRequestError):
    code = "unsupported_selector"


class UnsupportedFormatError(NamedRequestError):
    code = "unsupported_format"


class RecordNotInSourceError(NamedRequestError):
    code = "record_not_in_source"


class LoudCheckError(WaterwhiteError):
    """One of the four loud checks of Section 3.4 fired."""
    code = "loud_check_failed"


class StoreWriteError(WaterwhiteError):
    code = "store_write_refused"
