import { useEffect } from "react";
import { useVoiceState, type VoiceModality } from "../hooks/useVoiceState";
import { Elapsed } from "./Elapsed";
import type { SessionOut, V2AudioTurnResponse } from "../types/api";

interface VoicePTTProps {
  session: SessionOut;
  modality: VoiceModality;
  onModalityChange: (modality: VoiceModality) => void;
  onSessionUpdate: (session: SessionOut) => void;
  onFinished: (session: SessionOut) => void;
}

export function VoicePTT({
  session,
  modality,
  onModalityChange,
  onSessionUpdate,
  onFinished,
}: VoicePTTProps) {
  // Fold each completed voice turn (the transcribed answer + the freshly asked
  // question) into the visible conversation. The /audio response's session
  // payload carries no turns, so without this the transcript would freeze on
  // the opening question for the whole voice interview.
  const applyAudioTurn = (data: V2AudioTurnResponse) => {
    const next = [...(session.turns || [])];
    const openIdx = next.findIndex((t) => t.answer_text == null);
    if (openIdx >= 0) {
      next[openIdx] = {
        ...next[openIdx],
        answer_text: data.transcript_text,
        answered_at: new Date().toISOString(),
      };
    }
    const last = next[next.length - 1];
    const alreadyAsked =
      !!last && last.question_text === data.next_question && last.answer_text == null;
    if (data.next_question && !data.is_finished && !alreadyAsked) {
      next.push({
        id: `t_${Date.now()}`,
        index: next.length,
        turn_type: "main",
        question_text: data.next_question,
        answer_text: null,
        asked_at: new Date().toISOString(),
        answered_at: null,
      });
    }
    onSessionUpdate({
      ...session,
      status: data.session.status,
      status_message: data.session.status_message,
      total_turns_completed: data.session.total_turns_completed,
      current_index: data.session.current_turn_index,
      turns: next,
    });
  };

  const voice = useVoiceState(
    session.id,
    modality,
    onModalityChange,
    onSessionUpdate,
    onFinished,
    applyAudioTurn
  );

  const turns = session.turns || [];

  // Format duration as MM:SS
  const formatDuration = (ms: number) => {
    const totalSeconds = Math.floor(ms / 1000);
    const minutes = Math.floor(totalSeconds / 60);
    const seconds = totalSeconds % 60;
    return `${minutes}:${seconds.toString().padStart(2, "0")}`;
  };

  const getStateLabel = () => {
    switch (voice.voiceState) {
      case "idle":
        return voice.modality === "voice" ? "Preparing microphone…" : "Text mode";
      case "ready":
        return "Ready — record your answer";
      case "recording":
        return "Recording";
      case "processing":
        return "Transcribing your answer…";
      case "playback":
        return "Interviewer is speaking";
      case "error":
        return "Voice error occurred";
      case "fallback":
        return "Switched to text mode";
      default:
        return "";
    }
  };

  const getStateColor = () => {
    switch (voice.voiceState) {
      case "recording":
        return "bg-red-500 animate-pulse";
      case "processing":
        return "bg-amber-500 animate-pulse";
      case "playback":
        return "bg-indigo-500 animate-pulse";
      case "error":
      case "fallback":
        return "bg-red-500";
      case "ready":
        return "bg-green-500";
      default:
        return "bg-slate-400";
    }
  };

  const getBarTone = () => {
    switch (voice.voiceState) {
      case "recording":
        return "border-red-300 bg-red-50";
      case "processing":
        return "border-amber-300 bg-amber-50";
      case "playback":
        return "border-indigo-300 bg-indigo-50";
      case "error":
      case "fallback":
        return "border-red-300 bg-red-50";
      default:
        return "border-slate-200 bg-white";
    }
  };

  // Click-to-toggle recording. Press-and-hold via pointer down/up is unreliable
  // for a normal tap (down + immediate up races the async getUserMedia and
  // submits an empty clip), so recording is an explicit start / stop toggle.
  const toggleRecording = () => {
    if (voice.voiceState === "ready" && voice.recorderState.isSupported) {
      voice.startRecording();
    } else if (voice.voiceState === "recording") {
      voice.stopRecording();
    }
  };

  const handleKeyDown = (e: KeyboardEvent) => {
    if (e.repeat) return;
    const target = e.target as HTMLElement | null;
    const tag = target?.tagName?.toLowerCase();
    const isEditable =
      target?.isContentEditable ||
      tag === "input" ||
      tag === "textarea" ||
      tag === "select";

    if (e.key === " " && !isEditable) {
      if (
        (voice.voiceState === "ready" && voice.recorderState.isSupported) ||
        voice.voiceState === "recording"
      ) {
        e.preventDefault();
        toggleRecording();
      }
    }
  };

  useEffect(() => {
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("keydown", handleKeyDown);
    };
    // recorderState.state is a dep so the listener re-binds once the mic
    // actually reaches "recording" — otherwise a Space press seconds later runs
    // a stale stopRecording closure captured before getUserMedia resolved.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [voice.voiceState, voice.recorderState.state, voice.recorderState.isSupported]);

  const isRecording = voice.voiceState === "recording";
  const isReady = voice.voiceState === "ready" && voice.modality === "voice";
  const showSpaceHint = voice.modality === "voice" && (isReady || isRecording);

  return (
    <div className="space-y-2">
      {/* Slim control bar: state dot · label / timer · one action button ·
          "Type instead" link. The current question is not repeated here — it is
          the last item in the transcript above. */}
      <div
        role="status"
        aria-live="polite"
        className={`flex items-center gap-3 rounded-lg border px-3 py-2 ${getBarTone()}`}
      >
        <span
          className={`h-2.5 w-2.5 shrink-0 rounded-full ${getStateColor()}`}
          aria-hidden="true"
        />

        <div className="min-w-0 flex-1">
          <p className="truncate text-sm font-medium text-slate-700">
            {getStateLabel()}
            {isRecording && (
              <span className="ml-2 font-semibold tabular-nums text-red-700">
                {formatDuration(voice.recorderState.durationMs)}
              </span>
            )}
            {voice.playbackState.state === "playing" && (
              <span className="ml-2 tabular-nums text-indigo-700">
                {formatDuration(voice.playbackState.currentTime * 1000)} /{" "}
                {formatDuration(voice.playbackState.duration * 1000)}
              </span>
            )}
          </p>
          {voice.recorderState.error && (
            <p className="truncate text-xs text-red-600">{voice.recorderState.error}</p>
          )}
        </div>

        {isRecording ? (
          <button
            type="button"
            aria-pressed="true"
            aria-label="Stop recording and send your response"
            onClick={toggleRecording}
            className="flex h-10 shrink-0 items-center justify-center gap-2 rounded-full bg-red-600 px-5 text-sm font-semibold tracking-wide text-white shadow-sm transition-transform hover:bg-red-700 active:scale-95 focus-visible:ring-2 focus-visible:ring-red-600 focus-visible:ring-offset-2"
          >
            <span className="h-2.5 w-2.5 rounded-sm bg-white" aria-hidden="true" />
            Stop &amp; send
          </button>
        ) : isReady ? (
          <button
            type="button"
            aria-pressed="false"
            aria-label="Start recording your response"
            onClick={toggleRecording}
            className="flex h-10 shrink-0 items-center justify-center gap-2 rounded-full bg-indigo-600 px-5 text-sm font-semibold tracking-wide text-white shadow-sm transition-transform hover:bg-indigo-700 active:scale-95 focus-visible:ring-2 focus-visible:ring-indigo-600 focus-visible:ring-offset-2"
          >
            <span className="h-2.5 w-2.5 rounded-full bg-white" aria-hidden="true" />
            Record answer
          </button>
        ) : null}

        <button
          type="button"
          onClick={() => voice.setModality("text")}
          className="shrink-0 rounded text-xs font-medium text-slate-500 underline-offset-2 transition-colors hover:text-slate-700 hover:underline focus-visible:ring-2 focus-visible:ring-indigo-600"
        >
          Type instead
        </button>
      </div>

      {/* One-line keyboard caption — replaces the old multi-line hint block. */}
      {showSpaceHint && (
        <p className="text-center text-[11px] text-slate-400">
          Press{" "}
          <kbd className="rounded bg-slate-200 px-1 font-semibold text-slate-600">
            Space
          </kbd>{" "}
          {isRecording ? "to stop & send" : "to start recording"}
        </p>
      )}

      {/* Per-question "thinking" timer. Keyed on the turn count so it remounts
          and restarts from 0s for every answer the candidate submits. */}
      {voice.voiceState === "processing" && (
        <Elapsed
          key={`voice-think-${turns.length}`}
          label="Interviewer is evaluating your answer and preparing the next question"
        />
      )}

      {/* Error / Fallback Message */}
      {(voice.voiceState === "error" || voice.voiceState === "fallback") && voice.error && (
        <div
          role="alert"
          className="flex items-center justify-between rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700"
        >
          <span>{voice.error}</span>
          <button
            type="button"
            onClick={voice.clearError}
            className="min-h-[36px] rounded bg-red-600 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-red-700 focus-visible:ring-2 focus-visible:ring-red-600"
          >
            Dismiss
          </button>
        </div>
      )}
    </div>
  );
}
