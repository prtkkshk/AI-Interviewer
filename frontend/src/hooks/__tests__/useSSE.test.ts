import { renderHook, act } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { useSSE } from "../useSSE";

describe("useSSE", () => {
  it("returns initial state", () => {
    const { result } = renderHook(() => useSSE());
    expect(result.current.connected).toBe(false);
    expect(result.current.status).toBe("");
    expect(result.current.isGenerating).toBe(false);
    expect(result.current.completedQuestion).toBeNull();
    expect(result.current.isTerminated).toBe(false);
    expect(result.current.errorMessage).toBeNull();
  });

  it("handles turn.started event", () => {
    const { result } = renderHook(() => useSSE());
    act(() => {
      window.dispatchEvent(
        new CustomEvent("sse", {
          detail: {
            event: "turn.started",
            session_id: "s1",
            sequence: 1,
            timestamp: "",
            turn_index: 0,
          },
        })
      );
    });
    expect(result.current.connected).toBe(true);
    expect(result.current.status).toBe("Analyzing your answer...");
  });

  it("handles status event with progress and maps analyzing status", () => {
    const { result } = renderHook(() => useSSE());
    act(() => {
      window.dispatchEvent(
        new CustomEvent("sse", {
          detail: {
            event: "status",
            session_id: "s1",
            sequence: 1,
            timestamp: "",
            status: "analyzing",
            message: "Analyzing your response...",
            progress: 0.1,
          },
        })
      );
    });
    expect(result.current.status).toBe("Analyzing your answer...");
    expect(result.current.progress).toBe(0.1);
  });

  it("handles status event with planning status", () => {
    const { result } = renderHook(() => useSSE());
    act(() => {
      window.dispatchEvent(
        new CustomEvent("sse", {
          detail: {
            event: "status",
            session_id: "s1",
            sequence: 1,
            timestamp: "",
            status: "planning",
            message: "Planning next question...",
            progress: 0.3,
          },
        })
      );
    });
    expect(result.current.status).toBe("Planning the next question...");
    expect(result.current.progress).toBe(0.3);
  });

  it("handles status event with generating status", () => {
    const { result } = renderHook(() => useSSE());
    act(() => {
      window.dispatchEvent(
        new CustomEvent("sse", {
          detail: {
            event: "status",
            session_id: "s1",
            sequence: 1,
            timestamp: "",
            status: "generating",
            message: "Generating next question...",
            progress: 0.5,
          },
        })
      );
    });
    expect(result.current.status).toBe("Preparing your next question...");
    expect(result.current.progress).toBe(0.5);
  });

  it("handles question.generating event", () => {
    const { result } = renderHook(() => useSSE());
    act(() => {
      window.dispatchEvent(
        new CustomEvent("sse", {
          detail: {
            event: "question.generating",
            session_id: "s1",
            sequence: 1,
            timestamp: "",
            turn_index: 1,
          },
        })
      );
    });
    expect(result.current.isGenerating).toBe(true);
    expect(result.current.isValidating).toBe(false);
    expect(result.current.status).toBe("Preparing your next question...");
  });

  it("handles question.validating event", () => {
    const { result } = renderHook(() => useSSE());
    act(() => {
      window.dispatchEvent(
        new CustomEvent("sse", {
          detail: {
            event: "question.validating",
            session_id: "s1",
            sequence: 1,
            timestamp: "",
            turn_index: 1,
            attempt: 1,
          },
        })
      );
    });
    expect(result.current.isGenerating).toBe(false);
    expect(result.current.isValidating).toBe(true);
    expect(result.current.status).toBe("Validating question...");
  });

  it("handles question.complete event", () => {
    const { result } = renderHook(() => useSSE());
    act(() => {
      window.dispatchEvent(
        new CustomEvent("sse", {
          detail: {
            event: "question.complete",
            session_id: "s1",
            sequence: 1,
            timestamp: "",
            turn_index: 1,
            question_text: "What metrics would you track?",
          },
        })
      );
    });
    expect(result.current.isGenerating).toBe(false);
    expect(result.current.isValidating).toBe(false);
    expect(result.current.completedQuestion).toBe("What metrics would you track?");
    expect(result.current.status).toBe("Next question ready");
  });

  it("handles question.fallback event", () => {
    const { result } = renderHook(() => useSSE());
    act(() => {
      window.dispatchEvent(
        new CustomEvent("sse", {
          detail: {
            event: "question.fallback",
            session_id: "s1",
            sequence: 1,
            timestamp: "",
            turn_index: 1,
            question_text: "Fallback question",
            fallback_reason: "max retries",
          },
        })
      );
    });
    expect(result.current.completedQuestion).toBe("Fallback question");
    expect(result.current.status).toBe("Next question ready");
  });

  it("handles turn.completed event", () => {
    const { result } = renderHook(() => useSSE());
    act(() => {
      window.dispatchEvent(
        new CustomEvent("sse", {
          detail: {
            event: "turn.completed",
            session_id: "s1",
            sequence: 1,
            timestamp: "",
            turn_index: 0,
            turn_type: "main",
            question_text: "Q",
            answer_text: "A",
          },
        })
      );
    });
    expect(result.current.connected).toBe(false);
    expect(result.current.completedTurn).toEqual({
      turn_index: 0,
      question_text: "Q",
      answer_text: "A",
    });
    expect(result.current.status).toBe("Next question ready");
    expect(result.current.progress).toBe(1);
  });

  it("handles termination.final event", () => {
    const { result } = renderHook(() => useSSE());
    act(() => {
      window.dispatchEvent(
        new CustomEvent("sse", {
          detail: {
            event: "termination.final",
            session_id: "s1",
            sequence: 1,
            timestamp: "",
            reason: "target_duration_reached",
            final_turn_index: 5,
            total_turns: 5,
            termination_summary: "Interview complete",
          },
        })
      );
    });
    expect(result.current.isTerminated).toBe(true);
    expect(result.current.terminationMessage).toBe("Interview complete");
  });

  it("handles error event", () => {
    const { result } = renderHook(() => useSSE());
    act(() => {
      window.dispatchEvent(
        new CustomEvent("sse", {
          detail: {
            event: "error",
            session_id: "s1",
            sequence: 1,
            timestamp: "",
            error_code: "turn_processing_error",
            message: "Something went wrong",
            recoverable: true,
          },
        })
      );
    });
    expect(result.current.errorMessage).toBe("Something went wrong");
    expect(result.current.errorRecoverable).toBe(true);
  });

  it("handles heartbeat event without state change", () => {
    const { result } = renderHook(() => useSSE());
    const prev = { ...result.current };
    act(() => {
      window.dispatchEvent(
        new CustomEvent("sse", {
          detail: {
            event: "heartbeat",
            session_id: "s1",
            sequence: 1,
            timestamp: "",
            session_status: "processing",
          },
        })
      );
    });
    // State should not change on heartbeat
    expect(result.current.status).toBe(prev.status);
  });

  it("reset returns to initial state", () => {
    const { result } = renderHook(() => useSSE());
    act(() => {
      window.dispatchEvent(
        new CustomEvent("sse", {
          detail: {
            event: "turn.started",
            session_id: "s1",
            sequence: 1,
            timestamp: "",
            turn_index: 0,
          },
        })
      );
    });
    expect(result.current.connected).toBe(true);

    act(() => {
      result.current.reset();
    });
    expect(result.current.connected).toBe(false);
    expect(result.current.status).toBe("");
  });

  it("ignores events with no detail", () => {
    const { result } = renderHook(() => useSSE());
    const prev = { ...result.current };
    act(() => {
      window.dispatchEvent(new CustomEvent("sse", { detail: null }));
    });
    expect(result.current).toEqual(prev);
  });
});
