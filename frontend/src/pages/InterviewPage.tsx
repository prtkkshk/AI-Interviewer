import { useState, useRef, useEffect } from "react";
import { useMutation } from "@tanstack/react-query";
import { api, v2Api, isV2Unavailable, newClientTurnId } from "../api/client";
import { Elapsed } from "../components/Elapsed";
import { InterviewClock } from "../components/InterviewClock";
import { Transcript } from "../components/Transcript";
import { VoicePTT } from "../components/VoicePTT";
import { useSSE } from "../hooks/useSSE";
import type { SessionOut } from "../types/api";

export function InterviewPage({
  session,
  onSession,
  onFinished,
}: {
  session: SessionOut;
  onSession: (session: SessionOut) => void;
  onFinished: (session: SessionOut) => void;
}) {
  const sse = useSSE();
  const [draft, setDraft] = useState("");
  const [modality, setModality] = useState<"voice" | "text">(
    (session.modality as "voice" | "text") || "voice"
  );
  const bootstrapFiredRef = useRef(false);
  // Loading state for the opening-question fetch ONLY. It is deliberately a
  // local flag rather than a React-Query `isPending`: the bootstrap request is
  // fired from an effect, and under React 18 StrictMode a mutation fired from an
  // effect leaves its observer's `isPending` stuck `true` even after it settles
  // (the simulated unmount detaches the observer before the pending→success
  // transition). Its `onSuccess`/`onSettled` still run, so this flag — cleared
  // in `onSettled` and by the effect below once the question arrives — is a
  // reliable "still loading the first question" signal that can never leak into
  // the candidate-answer submit button.
  const [isBootstrapping, setIsBootstrapping] = useState(false);
  // Bootstrap failure message, tracked locally for the same StrictMode reason:
  // the mutation observer's `isError` can also be lost when the request fails
  // across the simulated unmount, so `onError` writes the message here instead.
  const [bootstrapError, setBootstrapError] = useState<string | null>(null);
  const [voiceError, setVoiceError] = useState<string | null>(null);
  const [showEndModal, setShowEndModal] = useState(false);
  const [liveAnnouncement, setLiveAnnouncement] = useState<string>("");

  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const endEarlyButtonRef = useRef<HTMLButtonElement>(null);
  const modalCancelButtonRef = useRef<HTMLButtonElement>(null);

  // Idempotency key for the in-flight text turn. It is only rotated after a
  // successful non-bootstrap submission, so the "Retry Turn" button reuses the
  // same key and the server de-duplicates (runtime-audit GROUP F).
  const currentTurnIdRef = useRef<string>(newClientTurnId());

  // Transcript length captured when a text turn is submitted. The "evaluating…"
  // indicator is hidden as soon as the next question lands (length grows),
  // instead of lingering until the request fully settles.
  const turnsAtSubmitRef = useRef<number>(0);

  // Durable per-session keys so a StrictMode double-mount / remount / reload
  // does not bootstrap the opening question twice (runtime-audit BUG-F1/F3).
  const bootstrapDoneKey = `aic_bootstrap_done_${session.id}`;
  const bootstrapCtidKey = `aic_bootstrap_ctid_${session.id}`;
  const getBootstrapCtid = () => {
    try {
      let id = sessionStorage.getItem(bootstrapCtidKey);
      if (!id) {
        id = newClientTurnId();
        sessionStorage.setItem(bootstrapCtidKey, id);
      }
      return id;
    } catch {
      return currentTurnIdRef.current;
    }
  };

  const isPaused = session.status === "paused";
  const isVoiceMode = modality === "voice";

  // Helper to map V2 session response to SessionOut preserving turns
  const mergeSession = (newSess: any, currentTurns: any[]) => {
    return {
      ...session,
      ...newSess,
      turns: newSess.turns && newSess.turns.length > 0 ? newSess.turns : currentTurns,
      revealed_findings: newSess.revealed_findings || session.revealed_findings || [],
    };
  };

  // Bootstrap the opening question when session starts with no turns.
  // The ref guard prevents React StrictMode's double-invoke from firing twice.
  useEffect(() => {
    if (bootstrapFiredRef.current) return;
    const hasNoTurns = !session.turns || session.turns.length === 0;
    const isActive = session.status === "created" || session.status === "in_progress";
    let alreadyBootstrapped = false;
    try {
      alreadyBootstrapped = sessionStorage.getItem(bootstrapDoneKey) === "1";
    } catch {
      alreadyBootstrapped = false;
    }
    if (hasNoTurns && isActive && !alreadyBootstrapped) {
      bootstrapFiredRef.current = true;
      try {
        sessionStorage.setItem(bootstrapDoneKey, "1");
      } catch {
        /* ignore */
      }
      setBootstrapError(null);
      setIsBootstrapping(true);
      bootstrapTurn.mutate();
    }
    // Only run on mount — session.id is the stable dependency
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [session.id]);

  // The opening question has landed (turns is non-empty) — the bootstrap load is
  // unambiguously finished, so clear its loading flag regardless of what the
  // mutation observer's status says. This is the guarantee that the text
  // composer can never stay stuck on "Loading question…" once a question is
  // visible; it is a completion signal, not a workaround that force-enables the
  // button.
  useEffect(() => {
    if (isBootstrapping && session.turns.length > 0) {
      setIsBootstrapping(false);
    }
  }, [isBootstrapping, session.turns.length]);

  // Announce latest question on turns update & focus textarea
  useEffect(() => {
    if (session.turns && session.turns.length > 0) {
      const lastTurn = session.turns[session.turns.length - 1];
      if (lastTurn && lastTurn.question_text) {
        setLiveAnnouncement(`Question ${session.turns.length}: ${lastTurn.question_text}`);
      }
    }
  }, [session.turns?.length]);

  // Manage focus when modal opens/closes
  useEffect(() => {
    if (showEndModal) {
      modalCancelButtonRef.current?.focus();
    } else {
      // Return focus if modal just closed
      endEarlyButtonRef.current?.focus();
    }
  }, [showEndModal]);

  // Handle Escape key to close modal
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && showEndModal) {
        setShowEndModal(false);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [showEndModal]);

  // POST an answer to the engine (V2 primary, V1 only on a genuine V2 outage) and
  // normalise the response. Shared by the opening-question bootstrap and every
  // candidate turn so both go through identical transport/fallback semantics.
  const postTurn = async (answer: string, clientTurnId: string) => {
    try {
      const v2Response = await v2Api.submitAnswer(session.id, answer, clientTurnId);
      return {
        session: v2Response.session,
        nextQuestion: v2Response.next_question,
        isFinished: v2Response.is_finished,
        turnIndex: v2Response.turn_index,
      };
    } catch (err) {
      // GROUP I: only fall back to V1 when V2 is genuinely unavailable.
      // A V2 4xx/5xx/timeout/idempotency conflict stays on V2 and surfaces
      // a retryable error — never silent V1 semantics for a V2 session.
      if (!isV2Unavailable(err)) throw err;
      const v1Response = await api.submitAnswer(session.id, answer);
      return {
        session: v1Response.session,
        nextQuestion: v1Response.next_turn?.question_text || null,
        isFinished: v1Response.finished,
        turnIndex: v1Response.session.current_index,
      };
    }
  };

  // Append the engine's next question to a turns list, guarding against a
  // double-push when a cancelled-then-resubmitted turn lands twice.
  const withNextQuestion = (turns: any[], nextQuestion: string | null, isFinished: boolean) => {
    const lastTurn = turns[turns.length - 1];
    const alreadyAsked =
      !!lastTurn && lastTurn.question_text === nextQuestion && lastTurn.answer_text === null;
    if (nextQuestion && !isFinished && !alreadyAsked) {
      turns.push({
        id: `t_${Date.now()}`,
        index: turns.length,
        turn_type: "main",
        question_text: nextQuestion,
        answer_text: null,
        asked_at: new Date().toISOString(),
        answered_at: null,
      });
    }
    return turns;
  };

  // Opening-question bootstrap. Separate from `submitTextTurn` on purpose: it is
  // the only turn call fired from an effect, and a mutation fired from an effect
  // has an unreliable `isPending` under StrictMode. Nothing reads
  // `bootstrapTurn.isPending` — the composer's enabled/disabled state depends
  // only on `submitTextTurn` (candidate answers) and the local `isBootstrapping`
  // flag, which is cleared in `onSettled` and by the turns-arrived effect above.
  const bootstrapTurn = useMutation({
    mutationFn: () => postTurn("", getBootstrapCtid()),
    onSuccess: (result) => {
      sse.reset();
      setBootstrapError(null);
      const updatedTurns = withNextQuestion(
        [...session.turns],
        result.nextQuestion,
        result.isFinished
      );
      onSession(mergeSession(result.session, updatedTurns));
      setTimeout(() => textareaRef.current?.focus(), 100);
    },
    onError: (err) => {
      sse.reset();
      setBootstrapError(
        (err as Error)?.message || "Could not load the first question. Please retry."
      );
      // A failed bootstrap must be retryable: clear the "already bootstrapped"
      // guards so the Retry button (or a remount) can fire it again.
      bootstrapFiredRef.current = false;
      try {
        sessionStorage.removeItem(bootstrapDoneKey);
      } catch {
        /* ignore */
      }
    },
    onSettled: () => {
      setIsBootstrapping(false);
    },
  });

  // Submit Answer in Text Mode. Only ever fired from the candidate's click /
  // retry handler — never from an effect — so `submitTextTurn.isPending` is a
  // trustworthy "this candidate answer is in flight" signal.
  const submitTextTurn = useMutation({
    onMutate: () => {
      turnsAtSubmitRef.current = session.turns.length;
      sse.reset();
    },
    mutationFn: (answer: string) => postTurn(answer, currentTurnIdRef.current),
    onSuccess: async (result, submittedAnswer) => {
      sse.reset();

      const updatedTurns = [...session.turns];
      setDraft("");
      // Rotate the idempotency key now that this submission has landed.
      currentTurnIdRef.current = newClientTurnId();
      // Mark last open turn as answered with the text that was actually sent.
      const openTurnIndex = updatedTurns.findIndex((t) => t.answer_text === null);
      if (openTurnIndex >= 0) {
        updatedTurns[openTurnIndex] = {
          ...updatedTurns[openTurnIndex],
          answer_text: submittedAnswer,
          answered_at: new Date().toISOString(),
        };
      }
      withNextQuestion(updatedTurns, result.nextQuestion, result.isFinished);

      const updatedSession = mergeSession(result.session, updatedTurns);
      onSession(updatedSession);

      if (result.isFinished) {
        const completed = await v2Api
          .completeSession(session.id)
          .catch((err) => {
            if (isV2Unavailable(err)) return api.completeSession(session.id);
            // V2 is up but /complete failed — the turn already reported
            // finished, so proceed with the optimistic session rather than
            // dropping into V1.
            return mergeSession(result.session, updatedTurns);
          });
        onFinished(mergeSession(completed, updatedTurns));
      } else {
        // Refocus textarea for next turn
        setTimeout(() => textareaRef.current?.focus(), 100);
      }
    },
    onError: () => {
      sse.reset();
      // Draft is intentionally left intact so the candidate can retry.
    },
  });

  const isBootstrapError = !!bootstrapError && session.turns.length === 0;

  // Pause Session
  const pauseSession = useMutation({
    mutationFn: async () => {
      try {
        const res = await v2Api.pauseSession(session.id);
        return res.session;
      } catch (err) {
        if (isV2Unavailable(err)) return { ...session, status: "paused" };
        throw err;
      }
    },
    onSuccess: (updated) => {
      onSession(mergeSession(updated, session.turns));
      setLiveAnnouncement("Interview paused.");
    },
    onError: () => setLiveAnnouncement("Could not pause the interview. Please try again."),
  });

  // Resume Session
  const resumeSession = useMutation({
    mutationFn: async () => {
      try {
        const res = await v2Api.resumeSession(session.id);
        return res.session;
      } catch (err) {
        if (isV2Unavailable(err)) return { ...session, status: "in_progress" };
        throw err;
      }
    },
    onSuccess: (updated) => {
      onSession(mergeSession(updated, session.turns));
      setLiveAnnouncement("Interview resumed.");
      setTimeout(() => textareaRef.current?.focus(), 100);
    },
    onError: () => setLiveAnnouncement("Could not resume the interview. Please try again."),
  });

  // End Session Early
  const endSession = useMutation({
    mutationFn: async () => {
      try {
        const res = await v2Api.endSession(session.id, "candidate_ended");
        return res.session;
      } catch (err) {
        if (isV2Unavailable(err)) return api.completeSession(session.id);
        throw err;
      }
    },
    onSuccess: (endedSession) => {
      setShowEndModal(false);
      onFinished(mergeSession(endedSession, session.turns));
    },
    onError: () =>
      setLiveAnnouncement("Could not end the interview. Please try again."),
  });

  // If the opening-question bootstrap somehow stays "pending" after it has
  // already produced turns (a stalled/duplicated request, or a StrictMode-stuck
  // observer), clear its loading flag so the text composer is never stuck
  // showing "Loading question…" with no way to submit.
  const clearStuckBootstrap = () => {
    if (isBootstrapping && session.turns.length > 0) {
      sse.reset();
      setIsBootstrapping(false);
      bootstrapTurn.reset();
    }
  };

  const switchModality = (next: "voice" | "text") => {
    clearStuckBootstrap();
    setModality(next);
  };

  const canSend = draft.trim().length > 0 && !submitTextTurn.isPending && !isPaused;

  const getRoleLabel = (role: string) =>
    role === "pm" ? "Product Manager" : "AI Product Manager";

  const getModeLabel = (mode: string) => {
    switch (mode) {
      case "product_sense":
        return "Product Sense";
      case "metrics":
        return "Execution / Metrics";
      case "behavioral":
        return "Behavioral";
      default:
        return "Standard";
    }
  };

  const answeredCount = session.turns.filter((t) => t.answer_text !== null).length;

  return (
    <div className="mx-auto flex min-h-screen max-w-4xl flex-col gap-6 p-4 md:p-8">
      {/* Screen Reader Live Region for Announcements */}
      <div className="sr-only" role="status" aria-live="polite" aria-atomic="true">
        {liveAnnouncement}
      </div>

      {/* Header Bar */}
      <header className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h1 className="text-xl font-semibold text-slate-900">
              {getRoleLabel(session.role)} ·{" "}
              <span className="text-indigo-600 font-medium">{getModeLabel(session.mode)}</span>
            </h1>
            <div className="flex flex-wrap items-center gap-2 mt-1.5 text-xs text-slate-500">
              {session.depth && (
                <span className="bg-slate-100 border border-slate-200 px-2 py-0.5 rounded capitalize font-medium text-slate-700">
                  Depth: {session.depth}
                </span>
              )}
              {session.difficulty_label && (
                <span className="bg-slate-100 border border-slate-200 px-2 py-0.5 rounded capitalize font-medium text-slate-700">
                  Difficulty: {session.difficulty_label}
                </span>
              )}
              <span className="bg-indigo-50 border border-indigo-200 text-indigo-700 px-2 py-0.5 rounded font-medium capitalize">
                Modality: {modality}
              </span>
              <span className="text-slate-400" aria-hidden="true">·</span>
              <span className="text-slate-600 font-medium">
                {session.status_message || `Turn ${answeredCount + 1}`}
              </span>
            </div>
          </div>

          {/* Total interview time — runs from entering the room until the
              session closes, straight through every thinking pause. */}
          <InterviewClock sessionId={session.id} startedAt={session.started_at} />

          {/* Action Controls */}
          <div className="flex items-center gap-2 self-start sm:self-center">
            {/* Modality Toggle */}
            <div role="radiogroup" aria-label="Interview modality" className="flex rounded-lg border border-slate-200 overflow-hidden text-xs">
              <button
                type="button"
                role="radio"
                aria-checked={modality === "text"}
                onClick={() => switchModality("text")}
                disabled={isPaused}
                className={`px-3 py-1.5 font-medium transition min-h-[36px] focus-visible:ring-2 focus-visible:ring-indigo-600 ${
                  modality === "text" ? "bg-indigo-600 text-white" : "bg-white text-slate-600 hover:bg-slate-50"
                }`}
              >
                Text
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={modality === "voice"}
                onClick={() => switchModality("voice")}
                disabled={isPaused}
                className={`px-3 py-1.5 font-medium transition min-h-[36px] focus-visible:ring-2 focus-visible:ring-indigo-600 ${
                  modality === "voice" ? "bg-indigo-600 text-white" : "bg-white text-slate-600 hover:bg-slate-50"
                }`}
              >
                Voice
              </button>
            </div>

            {/* Pause / Resume Button */}
            {isPaused ? (
              <button
                type="button"
                onClick={() => resumeSession.mutate()}
                disabled={resumeSession.isPending}
                aria-label="Resume interview session"
                className="px-3.5 py-1.5 text-xs font-semibold rounded-lg bg-emerald-600 text-white hover:bg-emerald-700 transition min-h-[36px] focus-visible:ring-2 focus-visible:ring-emerald-600"
              >
                Resume
              </button>
            ) : (
              <button
                type="button"
                onClick={() => pauseSession.mutate()}
                disabled={pauseSession.isPending}
                aria-label="Pause interview session"
                className="px-3.5 py-1.5 text-xs font-medium rounded-lg border border-slate-200 text-slate-700 hover:bg-slate-50 transition min-h-[36px] focus-visible:ring-2 focus-visible:ring-indigo-600"
              >
                Pause
              </button>
            )}

            {/* End Interview Button */}
            <button
              ref={endEarlyButtonRef}
              type="button"
              onClick={() => setShowEndModal(true)}
              aria-label="End interview early"
              className="px-3.5 py-1.5 text-xs font-medium rounded-lg text-red-600 hover:bg-red-50 transition min-h-[36px] focus-visible:ring-2 focus-visible:ring-red-600"
            >
              End early
            </button>
          </div>
        </div>
      </header>

      {/* Paused State Banner */}
      {isPaused && (
        <div role="status" aria-live="polite" className="rounded-xl border border-amber-300 bg-amber-50 p-6 text-center space-y-3 shadow-xs">
          <div className="text-2xl" aria-hidden="true">⏸️</div>
          <h2 className="text-lg font-semibold text-amber-950">Interview Paused</h2>
          <p className="text-sm text-amber-800 max-w-md mx-auto">
            Take a breather. The interview elapsed time is paused and your session is saved.
            Click below whenever you are ready to continue.
          </p>
          <button
            type="button"
            onClick={() => resumeSession.mutate()}
            disabled={resumeSession.isPending}
            className="rounded-lg bg-indigo-600 px-6 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 transition shadow-sm min-h-[44px] focus-visible:ring-2 focus-visible:ring-indigo-600"
          >
            {resumeSession.isPending ? "Resuming..." : "Resume Interview"}
          </button>
        </div>
      )}

      {/* Main Content Area */}
      <main className="flex-1 flex flex-col md:flex-row gap-6">
        {/* Transcript / Conversation History */}
        <div className="flex-1 space-y-4">
          <Transcript turns={session.turns} autoScrollToLatest />
        </div>

        {/* Metrics Mode Findings Side-Panel */}
        {session.mode === "metrics" && (
          <aside aria-labelledby="findings-heading" className="w-full md:w-64 shrink-0 rounded-xl border border-slate-200 bg-white p-4 shadow-xs h-fit md:sticky md:top-6">
            <h3 id="findings-heading" className="font-semibold text-slate-800 mb-3 flex items-center gap-2 text-sm">
              <svg xmlns="http://www.w3.org/2000/svg" className="h-4 w-4 text-indigo-500" viewBox="0 0 20 20" fill="currentColor" aria-hidden="true">
                <path fillRule="evenodd" d="M8 4a4 4 0 100 8 4 4 0 000-8zM2 8a6 6 0 1110.89 3.476l4.817 4.817a1 1 0 01-1.414 1.414l-4.816-4.816A6 6 0 012 8z" clipRule="evenodd" />
              </svg>
              Discovered Findings
            </h3>
            {session.revealed_findings && session.revealed_findings.length > 0 ? (
              <ul className="space-y-2 text-xs text-slate-600" aria-live="polite">
                {session.revealed_findings.map((finding, idx) => (
                  <li key={idx} className="flex gap-2 p-2 rounded bg-indigo-50/60 border border-indigo-100">
                    <span className="text-indigo-500 font-bold" aria-hidden="true">•</span>
                    <span>{finding}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-xs text-slate-400 italic">
                Ask targeted diagnostic questions to uncover metrics clues and root causes.
              </p>
            )}
          </aside>
        )}
      </main>

      {/* Footer Turn Submission Controls */}
      <footer className="sticky bottom-0 space-y-3 border-t border-slate-200 bg-slate-50/95 backdrop-blur-xs pt-4 pb-2">
        {/* Opening-question load — a distinct indicator that is never wired to
            the Submit button's enabled state. */}
        {isBootstrapping && session.turns.length === 0 && !isBootstrapError && (
          <Elapsed key="bootstrap" label="Loading your first question" />
        )}

        {/* Candidate answer in flight. */}
        {submitTextTurn.isPending &&
          session.turns.length === turnsAtSubmitRef.current && (
          <Elapsed
            key={`think-${session.turns.length}`}
            label={(seconds: number) => {
              if (sse.status) return sse.status;
              if (seconds < 8) return "Analyzing your answer...";
              if (seconds < 18) return "Planning the next question...";
              if (seconds < 32) return "Preparing your next question...";
              if (seconds < 42) return "Validating question...";
              return "Next question ready";
            }}
            onCancel={() => {
              sse.reset();
              submitTextTurn.reset();
            }}
          />
        )}

        {isBootstrapError && (
          <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <span>{bootstrapError}</span>
            <button
              type="button"
              onClick={() => {
                setBootstrapError(null);
                setIsBootstrapping(true);
                bootstrapTurn.mutate();
              }}
              disabled={isBootstrapping}
              className="rounded bg-red-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-red-700 transition disabled:opacity-50 min-h-[36px] focus-visible:ring-2 focus-visible:ring-red-600"
            >
              Retry loading question
            </button>
          </div>
        )}

        {submitTextTurn.isError && (
          <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <span>
              {(submitTextTurn.error as Error).message || "Submission failed"}
              {" — your draft was preserved."}
            </span>
            <button
              type="button"
              onClick={() => submitTextTurn.mutate(draft)}
              disabled={submitTextTurn.isPending || !draft.trim()}
              className="rounded bg-red-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-red-700 transition disabled:opacity-50 min-h-[36px] focus-visible:ring-2 focus-visible:ring-red-600"
            >
              Retry Turn
            </button>
          </div>
        )}

        {/* Voice PTT Interface — audio mode has no text composer; the "Type
            instead" link inside VoicePTT switches to text mode when needed. */}
        {isVoiceMode && !isPaused && (
          <VoicePTT
            session={session}
            modality={modality}
            onModalityChange={switchModality}
            onSessionUpdate={(updated) => onSession(mergeSession(updated, session.turns))}
            onFinished={(finished) => onFinished(mergeSession(finished, session.turns))}
          />
        )}

        {/* Text Input Interface */}
        {!isVoiceMode && !isPaused && (
          <div className="space-y-3">
            {voiceError && (
              <div role="alert" className="rounded-lg border border-amber-300 bg-amber-50 p-3 text-sm text-amber-900 flex items-center justify-between">
                <div>
                  <p className="font-semibold text-xs flex items-center gap-1.5">
                    <span aria-hidden="true">⚠️</span> Voice mode unavailable
                  </p>
                  <p className="text-xs text-amber-700 mt-0.5">{voiceError}</p>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setVoiceError(null);
                    setModality("voice");
                  }}
                  className="rounded bg-amber-700 px-3 py-1 text-xs font-semibold text-white hover:bg-amber-800 transition focus-visible:ring-2 focus-visible:ring-amber-700"
                >
                  Try Voice
                </button>
              </div>
            )}

            <label htmlFor="turn-answer-input" className="sr-only">
              Your answer to the interview question
            </label>
            <textarea
              id="turn-answer-input"
              ref={textareaRef}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              rows={5}
              autoFocus
              placeholder="Take your time — structure your answer before submitting."
              className="w-full resize-y rounded-lg border border-slate-300 p-3 text-sm focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 disabled:bg-slate-100 focus-visible:ring-2 focus-visible:ring-indigo-600"
            />

            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <span className="text-xs text-slate-500">
                {draft.trim().split(/\s+/).filter(Boolean).length === 1 ? "1 word" : `${draft.trim().split(/\s+/).filter(Boolean).length} words`} · click “Submit Answer” when you’re ready
              </span>
              <button
                type="button"
                onClick={() => submitTextTurn.mutate(draft)}
                disabled={!canSend}
                className="w-full sm:w-auto rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-700 shadow-xs min-h-[44px] focus-visible:ring-2 focus-visible:ring-indigo-600 focus-visible:ring-offset-2 disabled:bg-slate-200 disabled:text-slate-400 disabled:shadow-none disabled:cursor-not-allowed disabled:hover:bg-slate-200"
              >
                {submitTextTurn.isPending
                  ? sse.status || "Analyzing your answer..."
                  : "Submit Answer"}
              </button>
            </div>
          </div>
        )}
      </footer>

      {/* End Early Confirmation Modal */}
      {showEndModal && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="end-modal-title"
          aria-describedby="end-modal-desc"
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
        >
          <div className="w-full max-w-md rounded-xl bg-white p-6 shadow-xl space-y-4">
            <h3 id="end-modal-title" className="text-lg font-semibold text-slate-900">
              End Interview Early?
            </h3>
            <p id="end-modal-desc" className="text-sm text-slate-600">
              Are you sure you want to end this interview session now? Your completed turns will be saved and evaluated.
            </p>
            <div className="flex justify-end gap-3 pt-2">
              <button
                ref={modalCancelButtonRef}
                type="button"
                onClick={() => setShowEndModal(false)}
                className="rounded-lg border border-slate-300 px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 transition min-h-[40px] focus-visible:ring-2 focus-visible:ring-indigo-600"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => endSession.mutate()}
                disabled={endSession.isPending}
                className="rounded-lg bg-red-600 px-4 py-2 text-sm font-semibold text-white hover:bg-red-700 transition disabled:opacity-50 min-h-[40px] focus-visible:ring-2 focus-visible:ring-red-600"
              >
                {endSession.isPending ? "Ending..." : "Yes, End Interview"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}