"""Logging with PII redaction.

PRD s10: resume, JD and answer text must never reach plaintext logs. The filter drops the
fields rather than trusting every call site to remember (.agents/rules/security-privacy.md).
"""

from __future__ import annotations

import logging
import re
from typing import Any

REDACTED_FIELDS = frozenset(
    {
        "raw_resume_text",
        "raw_jd_text",
        "answer_text",
        "structured_profile",
        "resume_text",
        "jd_text",
        "messages",
        "prompt_body",
    }
)

# Regex pattern to match untrusted data blocks (<untrusted_data>...</untrusted_data>)
UNTRUSTED_DATA_PATTERN = re.compile(
    r"(<untrusted_data(?:\s+[^>]*)?>)(.*?)(</untrusted_data>)",
    re.DOTALL | re.IGNORECASE,
)

# Regex pattern to match PII field assignments in formatted log messages
PII_KV_PATTERN = re.compile(
    r"\b(raw_resume_text|raw_jd_text|answer_text|structured_profile|resume_text|jd_text|messages|prompt_body)\b\s*[:=]\s*(?:'[^']*'|\"[^\"]*\"|[^\s,;]+)",
    re.IGNORECASE,
)


def _redact_text(text: str) -> str:
    """Scan and redact untrusted data blocks and PII key-value occurrences in string."""
    text = UNTRUSTED_DATA_PATTERN.sub(r"\1[REDACTED]\3", text)
    text = PII_KV_PATTERN.sub(r"\1=[REDACTED]", text)
    return text


def _redact_value(val: Any) -> Any:
    if isinstance(val, str):
        return _redact_text(val)
    if isinstance(val, dict):
        return {
            k: ("[REDACTED]" if k in REDACTED_FIELDS else _redact_value(v)) for k, v in val.items()
        }
    if isinstance(val, list):
        return [_redact_value(item) for item in val]
    if isinstance(val, tuple):
        return tuple(_redact_value(item) for item in val)
    if isinstance(val, Exception):
        try:
            return type(val)(_redact_text(str(val)))
        except Exception:
            return _redact_text(str(val))
    return val


class RedactPIIFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        # 1. Attribute-level redaction
        for field in REDACTED_FIELDS:
            if hasattr(record, field):
                setattr(record, field, "[REDACTED]")

        # 2. Check record.args if passed as dict or tuple
        if isinstance(record.args, dict):
            record.args = _redact_value(record.args)
        elif isinstance(record.args, tuple):
            record.args = tuple(_redact_value(arg) for arg in record.args)

        # 3. Check record.msg if passed as dict or str
        if isinstance(record.msg, dict):
            record.msg = _redact_value(record.msg)
        elif isinstance(record.msg, str):
            record.msg = _redact_text(record.msg)

        return True


class RedactingFormatter(logging.Formatter):
    """Second layer of defense: scan-and-redact over the final formatted message text."""

    def format(self, record: logging.LogRecord) -> str:
        formatted = super().format(record)
        return _redact_text(formatted)


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(RedactingFormatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    handler.addFilter(RedactPIIFilter())

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
