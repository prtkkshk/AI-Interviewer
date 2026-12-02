"""V2 Interview Session API endpoints.

Phase 1.3 — Contract scaffolding. Phase 2.1 — TurnAnalyzer integration.
Phase 2.2 — InterviewPlanner integration.
Phase 3.0.1 — TurnController orchestration boundary.
Phase 3.0.4 — SSE streaming endpoint (transport layer only).

Endpoints are feature-flag gated and return correct response schemas.
The turn submission endpoint delegates to TurnController for orchestration.
The SSE streaming endpoint uses TurnController with an SSE adapter.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from uuid import uuid4
from datetime import UTC, datetime

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session as DBSession

from app.ai.provider import LLMProvider
from app.ai.speech import create_stt_provider, create_tts_provider
from app.config import get_settings
from app.db import get_db
from app.deps import current_user_id, get_provider
from app.errors import NotFound, V2NotEnabled
from app.models.enums import SessionStatus
from app.models.evaluation import EvaluationJob
from app.models.session import AudioTurn, InterviewSession
from app.schemas.speech import AudioFormat, SpeechProvider, STTConfig, STTInput, TTSConfig, TTSInput
from app.schemas.turn_controller import V2TurnOutput
from app.schemas.v2_api import (
    V2AudioTurnRequest,
    V2AudioTurnResponse,
    V2CreateInterviewRequest,
    V2EndSessionRequest,
    V2EndSessionResponse,
    V2PauseSessionRequest,
    V2PauseSessionResponse,
    V2PTTStartRequest,
    V2PTTStartResponse,
    V2ResumeSessionRequest,
    V2ResumeSessionResponse,
    V2SessionListItem,
    V2SessionListResponse,
    V2SessionResponse,
    V2SessionTurnResponse,
    V2SubmitTurnRequest,
    V2TurnResponse,
)
from app.services.evaluation_service import (
    run_evaluation_pipeline_background,
)


class GuardrailFlagOut(BaseModel):
    type: str
    severity: str
    message: str
    advice: str


class EvaluationReportResponse(BaseModel):
    status: str
    progress: int
    results: list[dict]
    guardrails: list[GuardrailFlagOut] = []


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2/sessions", tags=["v2-sessions"])


# ---------------------------------------------------------------------------
# V2 Session Completion & Evaluation
# ---------------------------------------------------------------------------


@router.post("/{session_id}/complete", response_model=V2SessionResponse)
async def complete_v2_session(
    session_id: str,
    background_tasks: BackgroundTasks,
    db: DBSession = Depends(get_db),
    user_id: str = Depends(current_user_id),
    provider: LLMProvider = Depends(get_provider),
) -> V2SessionResponse:
    """Complete a V2 session and enqueue evaluation job.

    This endpoint is used to explicitly trigger evaluation for a session
    that has already reached a terminal state (COMPLETED, etc.).
    """
    _require_v2_enabled()

    session = _get_session_with_ownership(db, session_id, user_id)

    if session.status not in (
        SessionStatus.COMPLETED,
        SessionStatus.ABANDONED,
        SessionStatus.PAUSED,
    ):
        raise HTTPException(
            status_code=409,
            detail={
                "code": "not_finished",
                "message": "Session is not in a finished state",
            },
        )

    # A paused/abandoned session that is being explicitly completed is a
    # terminal transition — record it so the evaluation reflects reality.
    if session.status in (SessionStatus.PAUSED, SessionStatus.ABANDONED):
        session.status = SessionStatus.COMPLETED
        if session.ended_at is None:
            session.ended_at = datetime.now(UTC).replace(tzinfo=None)
        if not session.termination_reason:
            session.termination_reason = "candidate_end"
        db.commit()

    # Enqueue evaluation job
    existing_job = db.query(EvaluationJob).filter_by(session_id=session_id, user_id=user_id).first()
    if not existing_job:
        job = EvaluationJob(session_id=session_id, user_id=user_id)
        db.add(job)
        db.commit()

        background_tasks.add_task(run_evaluation_pipeline_background, session_id, user_id, provider)

    return _session_to_response(session)


@router.get("/{session_id}/evaluation", response_model=EvaluationReportResponse)
async def get_v2_evaluation(
    session_id: str,
    db: DBSession = Depends(get_db),
    user_id: str = Depends(current_user_id),
) -> EvaluationReportResponse:
    """Get evaluation report for a V2 session."""
    _require_v2_enabled()

    job = db.query(EvaluationJob).filter_by(session_id=session_id, user_id=user_id).first()

    if not job:
        raise HTTPException(status_code=404, detail="Evaluation job not found")

    results = []
    guardrails = []
    if job.status == "succeeded":
        from app.models.evaluation import EvaluationResult, GuardrailFlag

        results = db.query(EvaluationResult).filter_by(session_id=session_id, user_id=user_id).all()
        flags = (
            db.query(GuardrailFlag)
            .filter_by(session_id=session_id, user_id=user_id, shown_to_user=True)
            .all()
        )
        for f in flags:
            from app.routers.sessions import _guardrail_copy

            message, advice = _guardrail_copy(f.type, f.detail or {})
            guardrails.append(
                {
                    "type": f.type,
                    "severity": f.severity,
                    "message": message,
                    "advice": advice,
                }
            )

    return EvaluationReportResponse(
        status=job.status,
        progress=job.progress,
        results=[
            {
                "dimension": r.dimension,
                "score": r.score,
                "confidence": r.confidence,
                "abstained": r.abstained,
                "rationale": r.rationale,
                "evidence": r.evidence,
            }
            for r in results
        ],
        guardrails=guardrails,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_v2_enabled() -> None:
    """Gate V2 endpoints behind the engine feature flag."""
    settings = get_settings()
    if not settings.v2_flags.engine_enabled:
        raise V2NotEnabled("V2 interview engine is not enabled")


def _session_to_response(session: InterviewSession) -> V2SessionResponse:
    """Build a public-safe V2 session response.

    Contains only candidate-visible fields. No internal state leaks.
    """
    answered = sum(1 for t in session.turns if t.answer_text)
    depth = session.depth or "medium"
    difficulty = session.difficulty_label or "standard"
    modality = session.modality or "text"
    target_duration = session.target_duration_min or 30
    max_turns = session.safety_max_turns or 12

    status_message = ""
    if session.status == SessionStatus.IN_PROGRESS:
        # V2_LOCKED_DECISIONS: no fixed user-facing question count
        # (runtime-audit BUG-J5). max_turns stays internal.
        status_message = f"Question {answered + 1}"
    elif session.status == SessionStatus.COMPLETED:
        status_message = "Interview complete"
    elif session.status == SessionStatus.PAUSED:
        status_message = "Session paused"
    elif session.status == SessionStatus.ABANDONED:
        status_message = "Interview ended"
    elif session.status == SessionStatus.CREATED:
        status_message = "Ready to begin"

    turns_list = [
        V2SessionTurnResponse(
            id=t.id,
            index=t.index,
            turn_type=t.turn_type,
            question_text=t.question_text,
            answer_text=t.answer_text,
            asked_at=t.asked_at,
            answered_at=t.answered_at,
        )
        for t in sorted(session.turns, key=lambda x: x.index)
    ]

    return V2SessionResponse(
        id=session.id,
        status=session.status,
        mode=session.mode,
        role=session.role,
        depth=depth,
        difficulty_label=difficulty,
        modality=modality,
        target_duration_minutes=target_duration,
        current_turn_index=answered,
        total_turns_completed=answered,
        max_turns=max_turns,
        status_message=status_message,
        created_at=session.created_at,
        started_at=session.started_at,
        ended_at=session.ended_at,
        termination_reason=session.termination_reason,
        turns=turns_list,
    )


def _get_session_with_ownership(db: DBSession, session_id: str, user_id: str) -> InterviewSession:
    """Load a session and verify ownership. Raises 404 if not found or unauthorized."""
    session = db.query(InterviewSession).filter_by(id=session_id, user_id=user_id).first()
    if session is None:
        raise NotFound(f"No session {session_id!r}")
    return session


def _init_difficulty_vector(difficulty_label: str, mode: str) -> dict:
    """Deterministically initialize a DifficultyVector from the user-facing label.

    Returns the vector serialized as a dict for JSON persistence.
    The raw vector is never exposed through the public API — only
    the difficulty_label string is returned to the candidate.
    """
    from app.ai.difficulty_engine import DifficultyEngine

    _label_to_level: dict[str, int] = {
        "beginner": 1,
        "standard": 2,
        "hard": 3,
        "expert": 4,
    }
    level = _label_to_level.get(difficulty_label, 2)
    vector = DifficultyEngine.calibrate_starting_difficulty(level, mode=mode)
    return vector.to_dict()


def _output_to_response(output: V2TurnOutput) -> V2TurnResponse:
    """Map TurnController output to the public V2TurnResponse.

    This is the ONLY place where Controller output is serialized for the client.
    The mapping is 1:1 on candidate-safe fields.
    """
    return V2TurnResponse(
        turn_accepted=output.turn_accepted,
        client_turn_id=output.client_turn_id,
        turn_index=output.turn_index,
        session=V2SessionResponse(
            id=output.session_id,
            status=output.session_status,
            mode=output.session_mode,
            role=output.session_role,
            depth=output.session_depth,
            difficulty_label=output.session_difficulty_label,
            modality=output.session_modality,
            target_duration_minutes=output.session_target_duration_minutes,
            current_turn_index=output.session_current_turn_index,
            total_turns_completed=output.session_total_turns_completed,
            max_turns=output.session_max_turns,
            status_message=output.session_status_message,
            created_at=output.session_created_at,
            started_at=output.session_started_at,
            ended_at=output.session_ended_at,
        ),
        next_question=output.next_question,
        next_question_id=output.next_question_id,
        next_turn_type=output.next_turn_type,
        is_finished=output.is_finished,
        termination_reason=output.termination_reason,
        status_message=output.status_message,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("", response_model=V2SessionResponse, status_code=201)
async def create_v2_interview(
    payload: V2CreateInterviewRequest,
    db: DBSession = Depends(get_db),
    user_id: str = Depends(current_user_id),
) -> V2SessionResponse:
    """Create a V2 interview session.

    V2 engine must be enabled. When disabled, returns 403.
    When enabled, creates a session with V2-specific fields populated.
    The actual V2 engine initialization (blueprint, budget, etc.)
    will be implemented in later phases.
    """
    _require_v2_enabled()

    settings = get_settings()
    now = datetime.now(UTC).replace(tzinfo=None)

    # Map depth to target/hard max durations
    depth_config = settings.v2_depth.get_depth_config(payload.depth)
    target_minutes, hard_max_minutes = depth_config

    session = InterviewSession(
        user_id=user_id,
        role=payload.role,
        mode=payload.mode,
        status=SessionStatus.CREATED,
        target_turns=6,
        model_profile=settings.model_profile,
        model_name=settings.resolved_model_name,
        # V2 fields
        depth=payload.depth,
        modality=payload.modality,
        difficulty_label=payload.starting_difficulty,
        difficulty_vector=_init_difficulty_vector(
            payload.starting_difficulty, payload.mode
        ),
        target_duration_min=target_minutes,
        hard_max_duration_min=hard_max_minutes,
        safety_max_turns=settings.v2_depth.safety_max_turns,
        created_at=now,
    )
    db.add(session)
    db.flush()  # flush to get session.id for the state row

    # --- Budget state initialization (4.3.1) ---
    # Persist the initialized InterviewBudget in the plan JSON so downstream
    # Planner and TerminationEngine can read it directly. safety_max_turns is
    # deliberately excluded from the JSON (it lives on InterviewSession and
    # must not leak into the plan or to the planner).
    from app.models.session import SessionState
    from app.schemas.interview_budget import initialize_budget_state

    budget_state = initialize_budget_state(payload.depth)
    state_row = SessionState(session_id=session.id)
    state_row.interview_plan = {"budget_state": budget_state}
    db.add(state_row)

    db.commit()
    db.refresh(session)

    return _session_to_response(session)


@router.get("/{session_id}", response_model=V2SessionResponse)
def get_v2_session(
    session_id: str,
    db: DBSession = Depends(get_db),
    user_id: str = Depends(current_user_id),
) -> V2SessionResponse:
    """Get V2 session details. User-scoped."""
    _require_v2_enabled()
    session = _get_session_with_ownership(db, session_id, user_id)
    return _session_to_response(session)


@router.get("", response_model=V2SessionListResponse)
def list_v2_sessions(
    db: DBSession = Depends(get_db),
    user_id: str = Depends(current_user_id),
) -> V2SessionListResponse:
    """List V2 sessions for the current user."""
    _require_v2_enabled()
    sessions = (
        db.query(InterviewSession)
        .filter_by(user_id=user_id)
        .filter(InterviewSession.depth.isnot(None))
        .order_by(InterviewSession.created_at.desc())
        .all()
    )
    items = []
    for s in sessions:
        answered = sum(1 for t in s.turns if t.answer_text)
        items.append(
            V2SessionListItem(
                id=s.id,
                status=s.status,
                mode=s.mode,
                role=s.role,
                depth=s.depth or "medium",
                difficulty_label=s.difficulty_label or "standard",
                modality=s.modality or "text",
                total_turns_completed=answered,
                created_at=s.created_at,
                started_at=s.started_at,
                ended_at=s.ended_at,
            )
        )
    return V2SessionListResponse(items=items)


@router.post("/{session_id}/turns", response_model=V2TurnResponse)
async def submit_v2_turn(
    session_id: str,
    payload: V2SubmitTurnRequest,
    background_tasks: BackgroundTasks,
    db: DBSession = Depends(get_db),
    user_id: str = Depends(current_user_id),
    provider: LLMProvider = Depends(get_provider),
) -> V2TurnResponse:
    """Submit a candidate turn in a V2 session.

    This is a thin adapter over TurnController. The router:
      1. Authenticates/resolves user (via dependency)
      2. Validates request (via Pydantic)
      3. Delegates to TurnController for orchestration
      4. Maps TurnController output to public response

    Phase 3.0.1 — Orchestration extracted to TurnController.
    """
    _require_v2_enabled()

    from app.services.turn_controller_factory import make_turn_controller

    controller = make_turn_controller(db=db, provider=provider)
    output = await controller.orchestrate_turn(
        user_id=user_id,
        session_id=session_id,
        answer_text=payload.answer_text,
        client_turn_id=payload.client_turn_id,
        modality="text",
    )

    if output.is_finished:
        existing_job = db.query(EvaluationJob).filter_by(session_id=session_id, user_id=user_id).first()
        if not existing_job:
            job = EvaluationJob(session_id=session_id, user_id=user_id)
            db.add(job)
            db.commit()
            background_tasks.add_task(run_evaluation_pipeline_background, session_id, user_id, provider)

    return _output_to_response(output)

# ---------------------------------------------------------------------------
# Async turn (start + poll): keeps every HTTP request short behind proxies.
# Results live in memory; this app runs as a single process.
# ---------------------------------------------------------------------------

_TURN_RESULTS: dict[str, dict] = {}
_TURN_TASKS: set[asyncio.Task] = set()


async def _run_turn_job(key: str, session_id: str, user_id: str, payload: V2SubmitTurnRequest) -> None:
    from app.db import SessionLocal
    from app.deps import get_provider
    from app.services.turn_controller_factory import make_turn_controller

    db = SessionLocal()
    try:
        provider = get_provider()
        controller = make_turn_controller(db=db, provider=provider)
        output = await controller.orchestrate_turn(
            user_id=user_id,
            session_id=session_id,
            answer_text=payload.answer_text,
            client_turn_id=payload.client_turn_id,
            modality="text",
        )
        if output.is_finished:
            existing = db.query(EvaluationJob).filter_by(session_id=session_id, user_id=user_id).first()
            if not existing:
                db.add(EvaluationJob(session_id=session_id, user_id=user_id))
                db.commit()
                t = asyncio.create_task(run_evaluation_pipeline_background(session_id, user_id, provider))
                _TURN_TASKS.add(t)
                t.add_done_callback(_TURN_TASKS.discard)
        _TURN_RESULTS[key]["result"] = _output_to_response(output).model_dump(mode="json")
        _TURN_RESULTS[key]["status"] = "done"
    except Exception as exc:  # noqa: BLE001
        db.rollback()
        logger.exception("async turn failed")
        code = getattr(exc, "code", "internal_error")
        msg = str(exc) if hasattr(exc, "http_status") else "Something went wrong. Please try again."
        _TURN_RESULTS[key]["error"] = {"code": code, "message": msg}
        _TURN_RESULTS[key]["status"] = "error"
    finally:
        db.close()


@router.post("/{session_id}/turns/start", status_code=202)
async def start_v2_turn(
    session_id: str,
    payload: V2SubmitTurnRequest,
    db: DBSession = Depends(get_db),
    user_id: str = Depends(current_user_id),
) -> dict:
    """Start a turn in the background and return immediately."""
    _require_v2_enabled()
    _get_session_with_ownership(db, session_id, user_id)
    key = f"{session_id}:{payload.client_turn_id or uuid4().hex}"
    existing = _TURN_RESULTS.get(key)
    if existing and existing["user_id"] == user_id:
        return {"turn_key": key, "status": existing["status"]}
    if len(_TURN_RESULTS) > 500:
        _TURN_RESULTS.pop(next(iter(_TURN_RESULTS)))
    _TURN_RESULTS[key] = {"user_id": user_id, "status": "pending", "result": None, "error": None}
    task = asyncio.create_task(_run_turn_job(key, session_id, user_id, payload))
    _TURN_TASKS.add(task)
    task.add_done_callback(_TURN_TASKS.discard)
    return {"turn_key": key, "status": "pending"}


@router.get("/{session_id}/turns/result/{turn_key:path}")
async def get_v2_turn_result(
    session_id: str,
    turn_key: str,
    user_id: str = Depends(current_user_id),
) -> dict:
    entry = _TURN_RESULTS.get(turn_key)
    if not entry or entry["user_id"] != user_id or not turn_key.startswith(f"{session_id}:"):
        raise HTTPException(status_code=404, detail="Turn not found")
    return {"status": entry["status"], "result": entry["result"], "error": entry["error"]}


# ---------------------------------------------------------------------------
# SSE Streaming endpoint (Phase 3.0.4)
# ---------------------------------------------------------------------------


@router.post("/{session_id}/turns/stream")
async def submit_v2_turn_stream(
    request: Request,
    session_id: str,
    payload: V2SubmitTurnRequest,
    db: DBSession = Depends(get_db),
    user_id: str = Depends(current_user_id),
) -> StreamingResponse:
    """SSE streaming endpoint for V2 turn processing.

    Streams candidate-safe events as TurnController processes the turn:
      turn.started → status updates → question events → turn.completed

    Architecture:
      SSE router → TurnController → internal events → SSE adapter → candidate

    The router is pure transport. It does NOT contain interview business logic.
    TurnController remains the single interview engine, shared with the
    synchronous endpoint.

    Phase 3.0.4 — SSE transport layer.
    """
    _require_v2_enabled()

    # Feature flag gate: streaming must be explicitly enabled
    settings = get_settings()
    if not settings.v2_streaming_enabled:
        raise V2NotEnabled("V2 streaming is not enabled. Use the synchronous endpoint.")

    # User scoping: verify session belongs to authenticated user
    session = _get_session_with_ownership(db, session_id, user_id)

    # Check session not already complete
    finished_states = (
        SessionStatus.COMPLETED,
        SessionStatus.EVALUATING,
        SessionStatus.EVALUATED,
    )
    if session.status in finished_states:
        raise HTTPException(
            status_code=409,
            detail={"code": "session_complete", "message": "Session is already finished"},
        )

    # Create SSE adapter for this request
    from app.services.sse_adapter import SSEAdapter

    adapter = SSEAdapter(session_id=session_id)

    async def _stream_generator():  # type: ignore[no-untyped-def]
        """Run TurnController and stream SSE events.

        The adapter's emit callback is passed to TurnController.
        TurnController emits internal events; the adapter translates
        them to public SSE event strings.

        This runs as a detached task, so it MUST own its own DB session and
        provider — the request-scoped `db` is closed by FastAPI as soon as the
        StreamingResponse is returned (runtime-audit BUG-J2).
        """
        from app.db import SessionLocal
        from app.services.turn_controller_factory import make_turn_controller

        start_time = time.perf_counter()
        task_db = SessionLocal()
        try:
            # Run TurnController with SSE event emission on an owned DB session
            controller = make_turn_controller(db=task_db, provider=get_provider())
            output = await controller.orchestrate_turn(
                user_id=user_id,
                session_id=session_id,
                answer_text=payload.answer_text,
                client_turn_id=payload.client_turn_id,
                event_callback=adapter.emit,
            )

            # The final output is also sent as a completion summary
            # (turn.completed event is already emitted by the controller)
            total_ms = int((time.perf_counter() - start_time) * 1000)
            logger.info(
                "SSE turn stream completed session=%s turn=%d latency_ms=%d",
                session_id, output.turn_index, total_ms,
            )

        except Exception as err:
            logger.exception("SSE turn stream error for session %s: %s", session_id, err)
            # Emit error event via adapter (candidate-safe only)
            from app.schemas.internal_events import ErrorEvent

            adapter.emit(ErrorEvent(
                session_id=session_id,
                turn_index=-1,
                error_code="turn_processing_error",
                message="Something went wrong processing your response. Please try again.",
                recoverable=True,
            ))
        finally:
            task_db.close()
            # Signal end of stream
            adapter.close()

    # Start the background task that runs TurnController
    # and streams events via the adapter
    asyncio.create_task(_stream_generator())

    # Return SSE streaming response
    # The adapter.stream() async generator yields SSE-formatted strings
    return StreamingResponse(
        adapter.stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Session Lifecycle endpoints (Phase 6.2)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Session Lifecycle endpoints (Phase 6.2)
# ---------------------------------------------------------------------------


@router.post("/{session_id}/pause", response_model=V2PauseSessionResponse)
async def pause_session(
    session_id: str,
    payload: V2PauseSessionRequest,
    db: DBSession = Depends(get_db),
    user_id: str = Depends(current_user_id),
) -> V2PauseSessionResponse:
    """Pause an in-progress session.

    The session must be in IN_PROGRESS state. Paused sessions can be resumed
    later without losing progress. Paused time does not count toward budget.
    """
    _require_v2_enabled()

    session = _get_session_with_ownership(db, session_id, user_id)

    if session.status != SessionStatus.IN_PROGRESS:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "invalid_state",
                "message": f"Cannot pause session in {session.status!r} state",
            },
        )

    now = datetime.now(UTC).replace(tzinfo=None)
    # PAUSED is distinct from ABANDONED (runtime-audit BUG-H1).
    session.status = SessionStatus.PAUSED
    # Do NOT reset paused_seconds — it is cumulative across pause/resume cycles
    # (runtime-audit BUG-H2). Only record when this pause began.
    session.paused_at = now
    db.commit()
    db.refresh(session)

    # Emit internal event for SSE

    # Try to emit to any active SSE connection for this session
    # (SSE adapter would need to be registered; this is best-effort)

    return V2PauseSessionResponse(
        session=_session_to_response(session),
        paused_at=now,
        status_message="Session paused. You can resume when ready.",
    )


@router.post("/{session_id}/resume", response_model=V2ResumeSessionResponse)
async def resume_session(
    session_id: str,
    payload: V2ResumeSessionRequest,
    db: DBSession = Depends(get_db),
    user_id: str = Depends(current_user_id),
) -> V2ResumeSessionResponse:
    """Resume a paused session.

    The session must be in PAUSED state. A genuinely ABANDONED session cannot be
    resumed (runtime-audit BUG-H3). Resuming restores the session to IN_PROGRESS.
    """
    _require_v2_enabled()

    session = _get_session_with_ownership(db, session_id, user_id)

    if session.status != SessionStatus.PAUSED:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "invalid_state",
                "message": f"Cannot resume session in {session.status!r} state",
            },
        )

    now = datetime.now(UTC).replace(tzinfo=None)
    session.status = SessionStatus.IN_PROGRESS
    # Calculate paused duration and add to paused_seconds
    if session.paused_at:
        paused_duration = int((now - session.paused_at).total_seconds())
        session.paused_seconds = (session.paused_seconds or 0) + paused_duration
    session.paused_at = None
    db.commit()
    db.refresh(session)

    return V2ResumeSessionResponse(
        session=_session_to_response(session),
        resumed_at=now,
        status_message="Session resumed. Continuing interview...",
    )


@router.post("/{session_id}/end", response_model=V2EndSessionResponse)
async def end_session(
    session_id: str,
    payload: V2EndSessionRequest,
    background_tasks: BackgroundTasks,
    db: DBSession = Depends(get_db),
    user_id: str = Depends(current_user_id),
    provider: LLMProvider = Depends(get_provider),
) -> V2EndSessionResponse:
    """End a session early (candidate-initiated).

    The session can be in IN_PROGRESS, CREATED, or PAUSED state.
    This triggers a graceful termination with candidate-safe summary and enqueues evaluation.
    """
    _require_v2_enabled()

    session = _get_session_with_ownership(db, session_id, user_id)

    if session.status in (SessionStatus.COMPLETED, SessionStatus.EVALUATING, SessionStatus.EVALUATED):
        raise HTTPException(
            status_code=409,
            detail={
                "code": "already_finished",
                "message": "Session is already finished",
            },
        )

    now = datetime.now(UTC).replace(tzinfo=None)
    session.status = SessionStatus.COMPLETED
    session.ended_at = now
    session.termination_reason = "candidate_end"
    db.commit()
    db.refresh(session)

    # Enqueue evaluation job
    existing_job = db.query(EvaluationJob).filter_by(session_id=session_id, user_id=user_id).first()
    if not existing_job:
        job = EvaluationJob(session_id=session_id, user_id=user_id)
        db.add(job)
        db.commit()

        background_tasks.add_task(run_evaluation_pipeline_background, session_id, user_id, provider)

    return V2EndSessionResponse(
        session=_session_to_response(session),
        ended_at=now,
        termination_reason="candidate_end",
        status_message="Interview ended at your request.",
    )


# ---------------------------------------------------------------------------
# Voice endpoints (Phase 7 implementation)
# ---------------------------------------------------------------------------


@router.post("/{session_id}/ptt/start", response_model=V2PTTStartResponse)
async def ptt_start(
    session_id: str,
    payload: V2PTTStartRequest,
    db: DBSession = Depends(get_db),
    user_id: str = Depends(current_user_id),
) -> V2PTTStartResponse:
    """Prepare for a push-to-talk voice turn.

    Validates that STT/TTS are configured and returns readiness info.
    """
    _require_v2_enabled()

    session = _get_session_with_ownership(db, session_id, user_id)

    if session.status not in (SessionStatus.IN_PROGRESS, SessionStatus.CREATED):
        raise HTTPException(
            status_code=409,
            detail={
                "code": "invalid_state",
                "message": f"Cannot start voice turn in {session.status!r} state",
            },
        )

    # Check voice configuration
    settings = get_settings()
    speech_config = settings.v2_speech

    if speech_config.stt_provider == "none" or speech_config.tts_provider == "none":
        raise HTTPException(
            status_code=400,
            detail={
                "code": "voice_not_configured",
                "message": "Voice not configured. Set AIC_V2_STT_PROVIDER and AIC_V2_TTS_PROVIDER.",
            },
        )

    # Get next turn index
    next_turn_index = len(session.turns)

    return V2PTTStartResponse(
        ready=True,
        session_id=session.id,
        turn_index=next_turn_index,
        stt_language=speech_config.stt_language,
        max_audio_duration_seconds=120,
        status_message="Voice turn ready. Start recording when ready.",
    )


@router.post("/{session_id}/audio", response_model=V2AudioTurnResponse)
async def submit_audio_turn(
    session_id: str,
    payload: V2AudioTurnRequest,
    background_tasks: BackgroundTasks,
    db: DBSession = Depends(get_db),
    user_id: str = Depends(current_user_id),
    provider: LLMProvider = Depends(get_provider),
) -> V2AudioTurnResponse:
    """Submit an audio turn for STT processing and run through TurnController.

    Flow:
    1. Decode base64 audio
    2. Run STT to get transcript
    3. Treat transcript as untrusted user input (wrap in untrusted data)
    4. Submit to TurnController for canonical interview processing
    4. Run TTS on the validated next question
    5. Persist AudioTurn metadata
    6. Return transcript + next question + optional audio payload
    """
    _require_v2_enabled()

    # Check voice configuration
    settings = get_settings()
    speech_config = settings.v2_speech

    if speech_config.stt_provider == "none" or speech_config.tts_provider == "none":
        raise HTTPException(
            status_code=400,
            detail={
                "code": "voice_not_configured",
                "message": "Voice not configured. Set AIC_V2_STT_PROVIDER and AIC_V2_TTS_PROVIDER.",
            },
        )

    session = _get_session_with_ownership(db, session_id, user_id)

    if session.status not in (SessionStatus.IN_PROGRESS, SessionStatus.CREATED):
        raise HTTPException(
            status_code=409,
            detail={
                "code": "invalid_state",
                "message": f"Cannot submit audio in {session.status!r} state",
            },
        )

    # Decode base64 audio
    audio_bytes = b""
    if payload.audio_data:
        try:
            audio_bytes = base64.b64decode(payload.audio_data)
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_audio", "message": f"Invalid base64 audio data: {e}"},
            ) from e

    if not audio_bytes:
        raise HTTPException(
            status_code=400,
            detail={"code": "no_audio", "message": "No audio data provided"},
        )

    # Initialize STT/TTS providers
    stt_config = STTConfig(
        provider=SpeechProvider(speech_config.stt_provider),
        model=speech_config.stt_model,
        language=speech_config.stt_language,
    )
    tts_config = TTSConfig(
        provider=SpeechProvider(speech_config.tts_provider),
        model=speech_config.tts_model if hasattr(speech_config, 'tts_model') else None,
        voice=speech_config.tts_voice,
        language=speech_config.stt_language,
    )

    # Get API key if needed
    api_key = settings.resolved_openai_api_key

    stt_provider = create_stt_provider(stt_config, api_key)
    tts_provider = create_tts_provider(tts_config, api_key)

    # --- Step 1: STT ---
    stt_input = STTInput(
        audio_data=audio_bytes,
        mime_type=payload.mime_type,
        session_id=session_id,
        user_id=user_id,
        language=payload.language,
    )
    stt_result = await stt_provider.transcribe(stt_input)
    stt_latency_ms = stt_result.latency_ms

    transcript = stt_result.transcript.strip()

    if not transcript:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "stt_empty",
                "message": "Speech recognition produced empty transcript. Please try again.",
            },
        )

    # Low confidence handling - still process but log warning
    if stt_result.confidence is not None and stt_result.confidence < 0.5:
        logger.warning(
            "Low STT confidence session=%s turn=%s confidence=%.2f transcript=%s",
            session_id,
            len(session.turns),
            stt_result.confidence,
            transcript[:100],
        )

    # --- Step 2: Submit to TurnController (treating transcript as untrusted user input) ---
    from app.services.turn_controller_factory import make_turn_controller

    controller = make_turn_controller(db=db, provider=provider)
    output = await controller.orchestrate_turn(
        user_id=user_id,
        session_id=session_id,
        answer_text=transcript,
        client_turn_id=payload.client_turn_id,
        modality="voice",
    )

    if output.is_finished:
        existing_job = db.query(EvaluationJob).filter_by(session_id=session_id, user_id=user_id).first()
        if not existing_job:
            job = EvaluationJob(session_id=session_id, user_id=user_id)
            db.add(job)
            db.commit()
            background_tasks.add_task(run_evaluation_pipeline_background, session_id, user_id, provider)

    # --- Step 3: TTS on the validated next question ---
    next_question = output.next_question
    tts_latency_ms = 0
    tts_result = None
    next_question_audio_b64: str | None = None
    next_question_audio_mime: str | None = None

    if next_question and not output.is_finished:
        tts_input = TTSInput(
            text=next_question,
            session_id=session_id,
            user_id=user_id,
            voice=tts_config.voice,
            language=tts_config.language,
            streaming=False,
            format=AudioFormat.MP3,
        )
        try:
            tts_result = await tts_provider.synthesize(tts_input)
            tts_latency_ms = tts_result.total_latency_ms
            if tts_result.audio_data:
                next_question_audio_b64 = base64.b64encode(tts_result.audio_data).decode("ascii")
                next_question_audio_mime = "audio/mp3"
        except Exception:
            logger.exception("TTS synthesis failed for session %s", session_id)

    # --- Step 4: Persist AudioTurn metadata ---
    # Upsert by turn_id: AudioTurn.turn_id is UNIQUE, so a retried or duplicate
    # /audio submission for the same answered turn must update, not insert
    # (runtime-audit BUG-J3).
    answered_turn = None
    for t in sorted(session.turns, key=lambda x: x.index):
        if t.index == output.turn_index:
            answered_turn = t
            break
    if answered_turn is None:
        answered_turn = session.turns[-1] if session.turns else None
    if answered_turn:
        existing_audio = (
            db.query(AudioTurn).filter_by(turn_id=answered_turn.id).first()
        )
        fields = dict(
            turn_index=output.turn_index,
            modality="voice",
            stt_provider=speech_config.stt_provider,
            stt_model=stt_result.model,
            stt_latency_ms=stt_latency_ms,
            stt_confidence=stt_result.confidence,
            tts_provider=speech_config.tts_provider,
            tts_model=tts_result.model if tts_result else None,
            tts_voice=tts_result.voice if tts_result else tts_config.voice,
            tts_latency_ms=tts_latency_ms,
            tts_total_latency_ms=tts_result.total_latency_ms if tts_result else None,
        )
        if existing_audio is not None:
            for key, value in fields.items():
                setattr(existing_audio, key, value)
        else:
            db.add(
                AudioTurn(
                    session_id=session_id,
                    user_id=user_id,
                    turn_id=answered_turn.id,
                    **fields,
                )
            )
        db.commit()

    # --- Step 5: Build response ---
    turn_response = _output_to_response(output)
    return V2AudioTurnResponse(
        turn_accepted=turn_response.turn_accepted,
        transcript_text=transcript,
        turn_index=turn_response.turn_index,
        session=turn_response.session,
        next_question=turn_response.next_question,
        next_question_audio_b64=next_question_audio_b64,
        next_question_audio_mime=next_question_audio_mime,
        is_finished=turn_response.is_finished,
        status_message=turn_response.status_message,
    )


# Need to import base64 and AudioFormat
