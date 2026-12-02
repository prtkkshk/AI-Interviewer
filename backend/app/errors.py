"""Typed application errors. Routers map these to HTTP status codes; nothing else does."""

from __future__ import annotations


class AICError(Exception):
    """Base class. ``code`` is a stable identifier the frontend may branch on."""

    code = "aic_error"
    http_status = 500


class NotFound(AICError):
    code = "not_found"
    http_status = 404


class LLMUnavailable(AICError):
    """Ollama is unreachable, too slow, or the configured model is missing."""

    code = "llm_unavailable"
    http_status = 503


class SchemaRepairFailed(AICError):
    """The model produced invalid JSON twice. We fail loudly rather than guess."""

    code = "schema_repair_failed"
    http_status = 502


class SessionAlreadyComplete(AICError):
    code = "session_complete"
    http_status = 409


class ProfileNotApproved(AICError):
    """PRD s6: the candidate must review and approve their profile before interviewing."""

    code = "profile_not_approved"
    http_status = 409


class Unauthorized(AICError):
    code = "unauthorized"
    http_status = 401


class Forbidden(AICError):
    code = "forbidden"
    http_status = 403


class RateLimited(AICError):
    code = "rate_limited"
    http_status = 429


class InternalError(AICError):
    code = "internal_error"
    http_status = 500


class V2NotEnabled(AICError):
    """V2 engine feature flag is disabled."""

    code = "v2_not_enabled"
    http_status = 403


class UnsupportedModality(AICError):
    """The requested modality is not available."""

    code = "unsupported_modality"
    http_status = 400


class TurnAlreadySubmitted(AICError):
    """A turn with this client_turn_id was already submitted."""

    code = "turn_already_submitted"
    http_status = 409


class InvalidTurnSubmission(AICError):
    """The turn submission is invalid (e.g., no open turn to answer)."""

    code = "invalid_turn_submission"
    http_status = 422


class DailyLimitReached(AICError):
    code = "daily_limit_reached"
    http_status = 429


class InviteRequired(AICError):
    code = "invite_required"
    http_status = 403
