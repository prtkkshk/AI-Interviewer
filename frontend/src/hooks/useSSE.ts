import { useCallback, useEffect, useRef, useState } from "react";

/**
 * SSE streaming state for the interview.
 * Phase 3.0.4: consumes candidate-safe SSE events from the V2 streaming endpoint.
 */
export interface SSEStreamState {
  /** Whether the SSE connection is active */
  connected: boolean;
  /** Current status message from the server */
  status: string;
  /** Progress (0.0 to 1.0) if reported */
  progress: number;
  /** The streaming question text (accumulated tokens) */
  streamingQuestion: string;
  /** Whether question generation is in progress */
  isGenerating: boolean;
  /** Whether the question has been validated by critic */
  isValidating: boolean;
  /** The final question text when generation completes */
  completedQuestion: string | null;
  /** Whether the session has terminated */
  isTerminated: boolean;
  /** Termination message if terminated */
  terminationMessage: string | null;
  /** Error message if an error occurred */
  errorMessage: string | null;
  /** Whether an error is recoverable */
  errorRecoverable: boolean;
  /** Last completed turn info */
  completedTurn: {
    turn_index: number;
    question_text: string;
    answer_text: string;
  } | null;
}

const initialState: SSEStreamState = {
  connected: false,
  status: "",
  progress: 0,
  streamingQuestion: "",
  isGenerating: false,
  isValidating: false,
  completedQuestion: null,
  isTerminated: false,
  terminationMessage: null,
  errorMessage: null,
  errorRecoverable: true,
  completedTurn: null,
};

// Helper to safely access event-specific fields
function field(d: Record<string, unknown>, key: string): unknown {
  return d[key];
}

// Helper to map backend status codes and messages to user-facing progress strings
function mapStatusMessage(rawStatus?: string, rawMessage?: string): string | null {
  const s = (rawStatus || "").toLowerCase();
  const m = (rawMessage || "").toLowerCase();
  if (s === "analyzing" || m.includes("analyz")) {
    return "Analyzing your answer...";
  }
  if (s === "planning" || m.includes("plan")) {
    return "Planning the next question...";
  }
  if (s === "generating" || m.includes("generat") || m.includes("prepar")) {
    return "Preparing your next question...";
  }
  if (s === "validating" || m.includes("validat")) {
    return "Validating question...";
  }
  if (s === "ready" || s === "complete" || m.includes("ready")) {
    return "Next question ready";
  }
  return rawMessage || rawStatus || null;
}

/**
 * Hook for consuming SSE streaming events from the V2 interview endpoint.
 *
 * Listens to CustomEvent("sse") dispatched by the v2Api.submitAnswerSSE()
 * fetch-based SSE client. This keeps the transport layer separate from
 * the state management.
 */
export function useSSE(): SSEStreamState & { reset: () => void } {
  const [state, setState] = useState<SSEStreamState>(initialState);
  const stateRef = useRef(state);
  stateRef.current = state;

  const handleSSEEvent = useCallback((event: Event) => {
    const raw = (event as CustomEvent<Record<string, unknown>>).detail;
    if (!raw || !raw.event) return;
    const eventType = raw.event as string;

    setState((prev) => {
      switch (eventType) {
        case "turn.started":
          return {
            ...prev,
            connected: true,
            status: "Analyzing your answer...",
            progress: 0,
            streamingQuestion: "",
            isGenerating: false,
            isValidating: false,
            completedQuestion: null,
            errorMessage: null,
          };

        case "status":
          return {
            ...prev,
            connected: true,
            status: mapStatusMessage(field(raw, "status") as string, field(raw, "message") as string) || prev.status,
            progress: (field(raw, "progress") as number) ?? prev.progress,
          };

        case "question.generating":
          return {
            ...prev,
            isGenerating: true,
            isValidating: false,
            streamingQuestion: "",
            status: "Preparing your next question...",
          };

        case "question.validating":
          return {
            ...prev,
            isGenerating: false,
            isValidating: true,
            status: "Validating question...",
          };

        case "question.complete":
          return {
            ...prev,
            isGenerating: false,
            isValidating: false,
            completedQuestion: field(raw, "question_text") as string,
            streamingQuestion: "",
            status: "Next question ready",
          };

        case "question.fallback":
          return {
            ...prev,
            isGenerating: false,
            isValidating: false,
            completedQuestion: field(raw, "question_text") as string,
            streamingQuestion: "",
            status: "Next question ready",
          };

        case "turn.completed":
          return {
            ...prev,
            connected: false,
            isGenerating: false,
            isValidating: false,
            completedTurn: {
              turn_index: field(raw, "turn_index") as number,
              question_text: field(raw, "question_text") as string,
              answer_text: field(raw, "answer_text") as string,
            },
            status: "Next question ready",
            progress: 1,
          };

        case "termination.warning":
          return {
            ...prev,
            status: (field(raw, "message") as string) || "Interview may conclude soon",
          };

        case "termination.final":
          return {
            ...prev,
            isTerminated: true,
            terminationMessage: (field(raw, "termination_summary") as string) || "Interview complete",
            status: "Interview complete",
            progress: 1,
          };

        case "error":
          return {
            ...prev,
            errorMessage: field(raw, "message") as string,
            errorRecoverable: field(raw, "recoverable") as boolean,
            isGenerating: false,
            isValidating: false,
            status: "Error occurred",
          };

        case "heartbeat":
          // Heartbeat keeps connection alive, no state change needed
          return prev;

        default:
          return prev;
      }
    });
  }, []);

  useEffect(() => {
    window.addEventListener("sse", handleSSEEvent);
    return () => window.removeEventListener("sse", handleSSEEvent);
  }, [handleSSEEvent]);

  const reset = useCallback(() => {
    setState(initialState);
  }, []);

  return { ...state, reset };
}
