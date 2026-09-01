import { useCallback, useEffect, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { v2Api } from "../api/client";
import { useAudioRecorder } from "./useAudioRecorder";
import { useAudioPlayback } from "./useAudioPlayback";
import type { V2AudioTurnResponse, V2PTTStartResponse } from "../types/api";

export type VoiceModality = "voice" | "text";

export type VoiceState =
  | "idle"
  | "ready"
  | "recording"
  | "processing"
  | "playback"
  | "error"
  | "fallback";

export interface VoiceStateContext {
  modality: VoiceModality;
  voiceState: VoiceState;
  isVoiceAvailable: boolean;
  pttReady: V2PTTStartResponse | null;
  lastTranscript: string | null;
  lastQuestion: string | null;
  error: string | null;
}

export interface VoiceActions {
  setModality: (modality: VoiceModality) => void;
  preparePTT: () => Promise<void>;
  startRecording: () => Promise<void>;
  stopRecording: () => Promise<void>;
  submitAudioTurn: () => Promise<void>;
  playQuestion: (audioBase64: string, mimeType?: string) => Promise<void>;
  stopPlayback: () => void;
  fallbackToText: (error: string) => void;
  clearError: () => void;
  reset: () => void;
}

export function useVoiceState(
  sessionId: string,
  modality: VoiceModality,
  onModalityChange: (modality: VoiceModality) => void,
  onSessionUpdate: (session: any) => void,
  onFinished: (session: any) => void,
  // Called with the full audio-turn payload so the caller can fold the
  // transcript + freshly asked question into the visible conversation. When
  // omitted we fall back to pushing the (turn-less) session summary.
  onAudioTurnComplete?: (data: V2AudioTurnResponse) => void
) {
  const [voiceState, setVoiceState] = useState<VoiceState>("idle");
  const [isVoiceAvailable, setIsVoiceAvailable] = useState(true);
  const [pttReady, setPttReady] = useState<V2PTTStartResponse | null>(null);
  const [lastTranscript, setLastTranscript] = useState<string | null>(null);
  const [lastQuestion, setLastQuestion] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const recorder = useAudioRecorder();
  const playback = useAudioPlayback();

  const fallbackToText = useCallback(
    (message: string) => {
      onModalityChange("text");
      setVoiceState("fallback");
      setIsVoiceAvailable(false);
      setError(message);
      recorder.reset();
      playback.reset();
    },
    [onModalityChange, recorder, playback]
  );

  const pttStartMutation = useMutation({
    mutationFn: () => v2Api.pttStart(sessionId),
    onSuccess: (data) => {
      setPttReady(data);
      if (data.ready) {
        setVoiceState("ready");
        setIsVoiceAvailable(true);
      } else {
        setVoiceState("fallback");
        setIsVoiceAvailable(false);
        setError("Voice not configured on server");
      }
    },
    onError: (err: Error) => {
      const message = err.message || "Failed to prepare voice";
      setVoiceState("fallback");
      setIsVoiceAvailable(false);
      setError(message);
    },
  });

  const submitAudioMutation = useMutation({
    mutationFn: (payload: {
      audio_data: string | null;
      mime_type: string;
      language: string;
    }) =>
      v2Api.submitAudioTurn(sessionId, {
        session_id: sessionId,
        audio_data: payload.audio_data,
        audio_file_ref: null,
        mime_type: payload.mime_type,
        language: payload.language,
        client_turn_id: null,
      }),
    onSuccess: async (data: V2AudioTurnResponse) => {
      setLastTranscript(data.transcript_text);
      setLastQuestion(data.next_question);

      if (data.is_finished) {
        onSessionUpdate(data.session);
        setVoiceState("idle");
        onFinished(data.session);
        return;
      }

      if (onAudioTurnComplete) {
        onAudioTurnComplete(data);
      } else {
        onSessionUpdate(data.session);
      }

      if (data.next_question_audio_b64) {
        setVoiceState("playback");
        playback.play(
          data.next_question_audio_b64,
          data.next_question_audio_mime || "audio/mp3"
        );
      } else {
        setVoiceState("ready");
      }
    },
    onError: (err: Error) => {
      const message = err.message || "Audio turn failed";
      if (message.includes("stt_empty") || message.includes("stt")) {
        fallbackToText("Speech recognition produced no transcript. Switched to text mode.");
      } else if (message.includes("voice_not_configured")) {
        fallbackToText("Voice not configured on server. Switched to text mode.");
      } else {
        setVoiceState("error");
        setError(message);
      }
    },
  });

  const pttMutate = pttStartMutation.mutate;
  const preparePTT = useCallback(async () => {
    if (modality !== "voice") return;
    setVoiceState("idle");
    pttMutate();
  }, [modality, pttMutate]);

  const startRecording = useCallback(async () => {
    if (!recorder.isSupported) {
      fallbackToText("Microphone not available");
      return;
    }
    try {
      setVoiceState("recording");
      await recorder.startRecording();
    } catch (e: any) {
      setVoiceState("error");
      setError(e?.message || "Failed to start recording");
    }
  }, [recorder, fallbackToText]);

  const stopRecording = useCallback(async () => {
    // A second Space press (or the "Stop & send" button) must always finalise
    // and submit whatever was captured — never silently discard a real answer.
    // If the mic never actually started (a fast double-tap before getUserMedia
    // resolved), the recorder aborts cleanly and the "processing" watchdog
    // recovers us; we do not special-case it here so the common path can't drop
    // audio.
    setVoiceState("processing");
    await recorder.stopRecording();
  }, [recorder]);

  const submitMutate = submitAudioMutation.mutate;
  const submitAudioTurn = useCallback(async () => {
    if (!recorder.audioBase64) {
      setError("No audio recorded");
      setVoiceState("error");
      return;
    }

    submitMutate({
      audio_data: recorder.audioBase64,
      mime_type: recorder.mimeType || "audio/webm",
      language: "en",
    });
    recorder.reset();
  }, [recorder, submitMutate]);

  const playQuestion = useCallback(
    async (audioBase64: string, mimeType: string = "audio/mp3") => {
      setVoiceState("playback");
      await playback.play(audioBase64, mimeType);
    },
    [playback]
  );

  const stopPlayback = useCallback(() => {
    playback.stop();
    setVoiceState("ready");
  }, [playback]);

  const clearError = useCallback(() => {
    setError(null);
    if (voiceState === "error" || voiceState === "fallback") {
      setVoiceState(modality === "voice" ? "ready" : "idle");
    }
  }, [voiceState, modality]);

  const reset = useCallback(() => {
    setVoiceState("idle");
    setPttReady(null);
    setLastTranscript(null);
    setLastQuestion(null);
    setError(null);
    recorder.reset();
    playback.reset();
  }, [recorder, playback]);

  // Auto-prepare PTT when modality switches to voice
  useEffect(() => {
    if (modality === "voice" && !pttReady && voiceState === "idle" && !pttStartMutation.isPending) {
      preparePTT();
    }
  }, [modality, pttReady, voiceState, pttStartMutation.isPending, preparePTT]);

  // Auto-submit audio as soon as the FileReader finishes encoding it to base64
  useEffect(() => {
    if (voiceState === "processing" && recorder.audioBase64 && !submitAudioMutation.isPending) {
      submitAudioTurn();
    }
  }, [voiceState, recorder.audioBase64, submitAudioMutation.isPending, submitAudioTurn]);

  // Watchdog timer: if we sit in "processing" with no audio ever materialising
  // (a fast double-tap that aborted the recording before the mic opened), drop
  // quietly back to "ready" so the candidate can just record again — no scary
  // error for what is effectively a no-op.
  useEffect(() => {
    if (voiceState === "processing") {
      const timer = setTimeout(() => {
        if (
          !submitAudioMutation.isPending &&
          !recorder.audioBase64 &&
          recorder.state !== "recording"
        ) {
          recorder.reset();
          setVoiceState(modality === "voice" ? "ready" : "idle");
        }
      }, 4000);
      return () => clearTimeout(timer);
    }
  }, [
    voiceState,
    recorder.audioBase64,
    recorder.state,
    submitAudioMutation.isPending,
    recorder,
    modality,
  ]);

  // When playback finishes, transition back to ready
  useEffect(() => {
    if (voiceState === "playback" && (playback.state === "idle" || playback.state === "error")) {
      setVoiceState("ready");
    }
  }, [voiceState, playback.state]);

  return {
    // State
    modality,
    voiceState,
    isVoiceAvailable,
    pttReady,
    lastTranscript,
    lastQuestion,
    error,
    recorderState: {
      state: recorder.state,
      durationMs: recorder.durationMs,
      error: recorder.error,
      isSupported: recorder.isSupported,
    },
    playbackState: {
      state: playback.state,
      duration: playback.duration,
      currentTime: playback.currentTime,
      error: playback.error,
    },
    // Actions
    setModality: onModalityChange,
    preparePTT,
    startRecording,
    stopRecording,
    submitAudioTurn,
    playQuestion,
    stopPlayback,
    fallbackToText,
    clearError,
    reset,
  };
}