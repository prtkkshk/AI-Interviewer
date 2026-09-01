from __future__ import annotations

import logging

from app.logging_config import RedactPIIFilter

CANARY = "CANARY-RESUME-7f3a91"


def test_answer_text_never_reaches_the_log_record(caplog):
    logger = logging.getLogger("aic.test")
    logger.addFilter(RedactPIIFilter())
    with caplog.at_level(logging.INFO):
        logger.info("turn_saved", extra={"answer_text": CANARY})
    assert CANARY not in caplog.text
    assert caplog.records[0].answer_text == "[REDACTED]"


def test_resume_and_profile_fields_are_redacted(caplog):
    logger = logging.getLogger("aic.test2")
    logger.addFilter(RedactPIIFilter())
    with caplog.at_level(logging.INFO):
        logger.info(
            "profile_parsed",
            extra={"raw_resume_text": CANARY, "structured_profile": {"x": CANARY}},
        )
    assert CANARY not in caplog.text
