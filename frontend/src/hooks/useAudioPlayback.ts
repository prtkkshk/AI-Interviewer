import { useCallback, useEffect, useRef, useState } from "react";

export type PlaybackState = "idle" | "loading" | "playing" | "paused" | "error";

export interface AudioPlaybackState {
  state: PlaybackState;
  duration: number;
  currentTime: number;
  error: string | null;
}

export interface UseAudioPlaybackReturn extends AudioPlaybackState {
  play: (audioBase64: string, mimeType?: string) => Promise<void>;
  pause: () => void;
  stop: () => void;
  reset: () => void;
}

const initialState: AudioPlaybackState = {
  state: "idle",
  duration: 0,
  currentTime: 0,
  error: null,
};

export function useAudioPlayback(): UseAudioPlaybackReturn {
  const [playbackState, setPlaybackState] = useState<AudioPlaybackState>(initialState);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const blobUrlRef = useRef<string | null>(null);
  const updateIntervalRef = useRef<number | null>(null);

  const cleanup = useCallback(() => {
    if (updateIntervalRef.current) {
      clearInterval(updateIntervalRef.current);
      updateIntervalRef.current = null;
    }
    if (audioRef.current) {
      try {
        audioRef.current.pause();
        audioRef.current.src = "";
        audioRef.current.load();
      } catch {
        /* ignore */
      }
      audioRef.current = null;
    }
    if (blobUrlRef.current) {
      try {
        URL.revokeObjectURL(blobUrlRef.current);
      } catch {
        /* ignore */
      }
      blobUrlRef.current = null;
    }
  }, []);

  const play = useCallback(
    async (audioBase64: string, mimeType: string = "audio/mp3") => {
      cleanup();

      try {
        setPlaybackState((prev) => ({ ...prev, state: "loading", error: null }));

        const audio = new Audio();
        audioRef.current = audio;

        // Convert base64 to blob URL
        const binaryString = atob(audioBase64);
        const bytes = new Uint8Array(binaryString.length);
        for (let i = 0; i < binaryString.length; i++) {
          bytes[i] = binaryString.charCodeAt(i);
        }
        const blob = new Blob([bytes], { type: mimeType });
        const blobUrl = URL.createObjectURL(blob);
        blobUrlRef.current = blobUrl;
        audio.src = blobUrl;

        await new Promise<void>((resolve, reject) => {
          audio.onloadeddata = () => resolve();
          audio.onerror = () => reject(new Error("Failed to load audio"));
          audio.load();
        });

        await audio.play();
        setPlaybackState((prev) => ({
          ...prev,
          state: "playing",
          duration: audio.duration || 0,
        }));

        updateIntervalRef.current = window.setInterval(() => {
          if (audioRef.current) {
            setPlaybackState((prev) => ({
              ...prev,
              currentTime: audioRef.current!.currentTime,
            }));
          }
        }, 100);

        audio.onended = () => {
          cleanup();
          setPlaybackState((prev) => ({ ...prev, state: "idle", currentTime: 0 }));
        };

        audio.onerror = () => {
          cleanup();
          setPlaybackState((prev) => ({
            ...prev,
            state: "error",
            error: "Playback failed",
          }));
        };
      } catch (err) {
        cleanup();
        const error = err as Error;
        setPlaybackState((prev) => ({
          ...prev,
          state: "error",
          error: error.message,
        }));
      }
    },
    [cleanup]
  );

  const pause = useCallback(() => {
    if (audioRef.current && playbackState.state === "playing") {
      audioRef.current.pause();
      setPlaybackState((prev) => ({ ...prev, state: "paused" }));
    }
  }, [playbackState.state]);

  const stop = useCallback(() => {
    cleanup();
    setPlaybackState((prev) => ({ ...prev, state: "idle", currentTime: 0 }));
  }, [cleanup]);

  const reset = useCallback(() => {
    cleanup();
    setPlaybackState(initialState);
  }, [cleanup]);

  useEffect(() => {
    return () => {
      cleanup();
    };
  }, [cleanup]);

  return {
    ...playbackState,
    play,
    pause,
    stop,
    reset,
  };
}