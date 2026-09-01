import { useCallback, useEffect, useRef, useState } from "react";

export type RecordingState = "idle" | "recording" | "processing";

export interface AudioRecorderState {
  state: RecordingState;
  audioBlob: Blob | null;
  audioBase64: string | null;
  durationMs: number;
  error: string | null;
  isSupported: boolean;
  mimeType?: string;
}

export interface UseAudioRecorderReturn extends AudioRecorderState {
  startRecording: () => Promise<void>;
  stopRecording: () => Promise<void>;
  reset: () => void;
}

const initialState: AudioRecorderState = {
  state: "idle",
  audioBlob: null,
  audioBase64: null,
  durationMs: 0,
  error: null,
  isSupported:
    typeof navigator !== "undefined" &&
    navigator.mediaDevices?.getUserMedia !== undefined,
};

const getSupportedMimeType = (): string | undefined => {
  if (typeof MediaRecorder === "undefined" || !MediaRecorder.isTypeSupported) {
    return undefined;
  }
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/mp4",
    "audio/ogg;codecs=opus",
  ];
  for (const candidate of candidates) {
    if (MediaRecorder.isTypeSupported(candidate)) {
      return candidate;
    }
  }
  return undefined;
};

export function useAudioRecorder(): UseAudioRecorderReturn {
  const [recorderState, setRecorderState] = useState<AudioRecorderState>(initialState);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const startTimeRef = useRef<number>(0);
  const animationFrameRef = useRef<number | null>(null);
  const isStartPendingRef = useRef<boolean>(false);
  const cancelRequestedRef = useRef<boolean>(false);
  const chosenMimeTypeRef = useRef<string | undefined>(undefined);

  const stopDurationTimer = useCallback(() => {
    if (animationFrameRef.current !== null) {
      cancelAnimationFrame(animationFrameRef.current);
      animationFrameRef.current = null;
    }
    startTimeRef.current = 0;
  }, []);

  const updateDuration = useCallback(() => {
    if (startTimeRef.current > 0) {
      const duration = Date.now() - startTimeRef.current;
      setRecorderState((prev) => ({ ...prev, durationMs: duration }));
      animationFrameRef.current = requestAnimationFrame(updateDuration);
    }
  }, []);

  const startRecording = useCallback(async () => {
    if (!initialState.isSupported) {
      setRecorderState((prev) => ({
        ...prev,
        error: "Audio recording not supported in this browser",
      }));
      return;
    }

    if (isStartPendingRef.current || mediaRecorderRef.current?.state === "recording") {
      return;
    }

    isStartPendingRef.current = true;
    cancelRequestedRef.current = false;
    stopDurationTimer();

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      streamRef.current = stream;

      // Check if cancellation or stop was requested while getUserMedia was resolving
      if (cancelRequestedRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
        isStartPendingRef.current = false;
        cancelRequestedRef.current = false;
        stopDurationTimer();
        setRecorderState(initialState);
        return;
      }

      const mimeType = getSupportedMimeType();
      chosenMimeTypeRef.current = mimeType;
      const options: MediaRecorderOptions = mimeType ? { mimeType } : {};
      const mediaRecorder = new MediaRecorder(stream, options);

      chunksRef.current = [];
      startTimeRef.current = Date.now();

      mediaRecorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          chunksRef.current.push(event.data);
        }
      };

      mediaRecorder.onstop = () => {
        stopDurationTimer();
        setRecorderState((prev) => ({ ...prev, state: "processing" }));

        const blobType = chosenMimeTypeRef.current || "audio/webm";
        const blob = new Blob(chunksRef.current, { type: blobType });
        const reader = new FileReader();
        reader.onloadend = () => {
          const resultStr = (reader.result as string) || "";
          const base64 = resultStr.includes(",") ? resultStr.split(",")[1] : resultStr;
          setRecorderState((prev) => ({
            ...prev,
            state: "processing",
            audioBlob: blob,
            audioBase64: base64,
            mimeType: blobType,
          }));
        };
        reader.readAsDataURL(blob);

        if (streamRef.current) {
          streamRef.current.getTracks().forEach((track) => track.stop());
          streamRef.current = null;
        }
      };

      mediaRecorder.onerror = (event) => {
        console.error("MediaRecorder error:", event);
        stopDurationTimer();
        setRecorderState((prev) => ({
          ...prev,
          state: "idle",
          error: "Recording failed",
        }));
        if (streamRef.current) {
          streamRef.current.getTracks().forEach((track) => track.stop());
          streamRef.current = null;
        }
      };

      mediaRecorderRef.current = mediaRecorder;
      isStartPendingRef.current = false;
      mediaRecorder.start(100); // 100ms chunks

      setRecorderState((prev) => ({
        ...prev,
        state: "recording",
        error: null,
        audioBlob: null,
        audioBase64: null,
        durationMs: 0,
        mimeType,
      }));

      animationFrameRef.current = requestAnimationFrame(updateDuration);
    } catch (err) {
      isStartPendingRef.current = false;
      cancelRequestedRef.current = false;
      stopDurationTimer();
      const error = err as Error;
      let message = "Failed to start recording";
      if (error.name === "NotAllowedError" || error.name === "PermissionDeniedError") {
        message = "Microphone permission denied";
      } else if (error.name === "NotFoundError") {
        message = "No microphone found";
      } else if (error.name === "NotReadableError") {
        message = "Microphone is in use by another application";
      }
      setRecorderState((prev) => ({
        ...prev,
        state: "idle",
        error: message,
      }));
    }
  }, [stopDurationTimer, updateDuration]);

  const stopRecording = useCallback(async () => {
    if (isStartPendingRef.current) {
      cancelRequestedRef.current = true;
      stopDurationTimer();
      return;
    }

    if (mediaRecorderRef.current && mediaRecorderRef.current.state === "recording") {
      try {
        mediaRecorderRef.current.stop();
      } catch (e) {
        console.error("Error stopping MediaRecorder:", e);
      }
    }
    stopDurationTimer();
  }, [stopDurationTimer]);

  const reset = useCallback(() => {
    isStartPendingRef.current = false;
    cancelRequestedRef.current = false;
    stopDurationTimer();

    if (mediaRecorderRef.current) {
      try {
        if (mediaRecorderRef.current.state === "recording") {
          mediaRecorderRef.current.stop();
        }
      } catch {
        /* ignore */
      }
      mediaRecorderRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    chunksRef.current = [];
    setRecorderState(initialState);
  }, [stopDurationTimer]);

  useEffect(() => {
    return () => {
      stopDurationTimer();
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, [stopDurationTimer]);

  return {
    ...recorderState,
    startRecording,
    stopRecording,
    reset,
  };
}