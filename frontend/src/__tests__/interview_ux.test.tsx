import { render, screen, fireEvent, waitFor, act } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { InterviewPage } from "../pages/InterviewPage";
import { api, v2Api } from "../api/client";
import type { SessionOut, V2SessionResponse, V2TurnResponse } from "../types/api";

class FakeApiError extends Error {
  code?: string;
  status?: number;
  constructor(message: string, status?: number, code?: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

function renderWithQuery(ui: React.ReactElement) {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  });
  return render(
    <QueryClientProvider client={queryClient}>{ui}</QueryClientProvider>
  );
}

describe("Interview UX & Controls (InterviewPage)", () => {
  const sampleActiveSession: SessionOut = {
    id: "sess_v2_active",
    role: "pm",
    mode: "product_sense",
    status: "in_progress",
    target_turns: 6,
    answered_count: 1,
    current_index: 1,
    model_name: "v2-engine",
    created_at: new Date().toISOString(),
    started_at: new Date().toISOString(),
    ended_at: null,
    depth: "medium",
    difficulty_label: "standard",
    modality: "text",
    target_duration_minutes: 35,
    status_message: "Turn 2 of 12",
    turns: [
      {
        id: "t_0",
        index: 0,
        turn_type: "main",
        question_text: "How would you design a notifications system for LinkedIn?",
        answer_text: "I would start by segmenting user intents into immediate vs digest notifications.",
        asked_at: new Date().toISOString(),
        answered_at: new Date().toISOString(),
      },
      {
        id: "t_1",
        index: 1,
        turn_type: "pushback",
        question_text: "What happens if high-volume creators overwhelm candidate feeds? How do you rate limit without degrading user engagement?",
        answer_text: null,
        asked_at: new Date().toISOString(),
        answered_at: null,
      },
    ],
    revealed_findings: [],
  };

  it("renders candidate-safe header with role, mode, depth, difficulty, and no internal state leaks", () => {
    renderWithQuery(
      <InterviewPage
        session={sampleActiveSession}
        onSession={vi.fn()}
        onFinished={vi.fn()}
      />
    );

    // Visible public fields
    expect(screen.getByText("Product Manager ·")).toBeDefined();
    expect(screen.getByText("Product Sense")).toBeDefined();
    expect(screen.getByText("Depth: medium")).toBeDefined();
    expect(screen.getByText("Difficulty: standard")).toBeDefined();
    expect(screen.getByText("Turn 2 of 12")).toBeDefined();

    // Verify questions in transcript
    expect(screen.getByText("How would you design a notifications system for LinkedIn?")).toBeDefined();
    expect(
      screen.getByText(
        "What happens if high-volume creators overwhelm candidate feeds? How do you rate limit without degrading user engagement?"
      )
    ).toBeDefined();

    // Verify NO internal engine states are leaked
    expect(screen.queryByText(/planner_decision/i)).toBeNull();
    expect(screen.queryByText(/difficulty_vector/i)).toBeNull();
    expect(screen.queryByText(/budget_state/i)).toBeNull();
    expect(screen.queryByText(/coverage_target/i)).toBeNull();
    expect(screen.queryByText(/critic_reasoning/i)).toBeNull();
  });

  it("handles pause and resume controls properly", async () => {
    const onSession = vi.fn();
    const pausedV2Session: V2SessionResponse = {
      id: "sess_v2_active",
      status: "paused",
      role: "pm",
      mode: "product_sense",
      depth: "medium",
      difficulty_label: "standard",
      modality: "text",
      target_duration_minutes: 35,
      current_turn_index: 1,
      total_turns_completed: 1,
      max_turns: 12,
      status_message: "Session paused",
      created_at: new Date().toISOString(),
      started_at: new Date().toISOString(),
      ended_at: null,
    };

    vi.spyOn(v2Api, "pauseSession").mockResolvedValue({
      session: pausedV2Session,
      paused_at: new Date().toISOString(),
      status_message: "Session paused. You can resume when ready.",
    });

    renderWithQuery(
      <InterviewPage
        session={sampleActiveSession}
        onSession={onSession}
        onFinished={vi.fn()}
      />
    );

    // Click Pause
    const pauseButton = screen.getByText("Pause");
    fireEvent.click(pauseButton);

    await waitFor(() => {
      expect(v2Api.pauseSession).toHaveBeenCalledWith("sess_v2_active");
      expect(onSession).toHaveBeenCalledWith(
        expect.objectContaining({
          status: "paused",
        })
      );
    });
  });

  it("renders paused banner and allows resuming when session is paused", async () => {
    const onSession = vi.fn();
    const pausedSession: SessionOut = {
      ...sampleActiveSession,
      status: "paused",
    };

    const resumedV2Session: V2SessionResponse = {
      id: "sess_v2_active",
      status: "in_progress",
      role: "pm",
      mode: "product_sense",
      depth: "medium",
      difficulty_label: "standard",
      modality: "text",
      target_duration_minutes: 35,
      current_turn_index: 1,
      total_turns_completed: 1,
      max_turns: 12,
      status_message: "Session resumed",
      created_at: new Date().toISOString(),
      started_at: new Date().toISOString(),
      ended_at: null,
    };

    vi.spyOn(v2Api, "resumeSession").mockResolvedValue({
      session: resumedV2Session,
      resumed_at: new Date().toISOString(),
      status_message: "Session resumed.",
    });

    renderWithQuery(
      <InterviewPage
        session={pausedSession}
        onSession={onSession}
        onFinished={vi.fn()}
      />
    );

    expect(screen.getByText("Interview Paused")).toBeDefined();

    // Click Resume
    const resumeButton = screen.getByRole("button", { name: "Resume Interview" });
    fireEvent.click(resumeButton);

    await waitFor(() => {
      expect(v2Api.resumeSession).toHaveBeenCalledWith("sess_v2_active");
      expect(onSession).toHaveBeenCalledWith(
        expect.objectContaining({
          status: "in_progress",
        })
      );
    });
  });

  it("shows confirmation modal before ending early and ends session", async () => {
    const onFinished = vi.fn();
    const endedV2Session: V2SessionResponse = {
      id: "sess_v2_active",
      status: "completed",
      role: "pm",
      mode: "product_sense",
      depth: "medium",
      difficulty_label: "standard",
      modality: "text",
      target_duration_minutes: 35,
      current_turn_index: 1,
      total_turns_completed: 1,
      max_turns: 12,
      status_message: "Interview ended",
      created_at: new Date().toISOString(),
      started_at: new Date().toISOString(),
      ended_at: new Date().toISOString(),
    };

    vi.spyOn(v2Api, "endSession").mockResolvedValue({
      session: endedV2Session,
      ended_at: new Date().toISOString(),
      termination_reason: "candidate_ended",
      status_message: "Interview ended at your request.",
    });

    renderWithQuery(
      <InterviewPage
        session={sampleActiveSession}
        onSession={vi.fn()}
        onFinished={onFinished}
      />
    );

    // Click End early
    fireEvent.click(screen.getByText("End early"));

    // Modal should appear
    expect(screen.getByText("End Interview Early?")).toBeDefined();

    // Confirm end
    fireEvent.click(screen.getByText("Yes, End Interview"));

    await waitFor(() => {
      expect(v2Api.endSession).toHaveBeenCalledWith("sess_v2_active", "candidate_ended");
      expect(onFinished).toHaveBeenCalledWith(
        expect.objectContaining({
          status: "completed",
        })
      );
    });
  });

  it("submits answer in text mode and updates session turns", async () => {
    const onSession = vi.fn();
    const mockTurnResponse: V2TurnResponse = {
      turn_accepted: true,
      client_turn_id: null,
      turn_index: 1,
      session: {
        id: "sess_v2_active",
        status: "in_progress",
        role: "pm",
        mode: "product_sense",
        depth: "medium",
        difficulty_label: "standard",
        modality: "text",
        target_duration_minutes: 35,
        current_turn_index: 2,
        total_turns_completed: 2,
        max_turns: 12,
        status_message: "Turn 3 of 12",
        created_at: new Date().toISOString(),
        started_at: new Date().toISOString(),
        ended_at: null,
      },
      next_question: "How would you measure the success of this rate-limiting mechanism?",
      next_question_id: "q_next_3",
      next_turn_type: "main",
      is_finished: false,
      termination_reason: null,
      status_message: "Turn accepted",
    };

    vi.spyOn(v2Api, "submitAnswer").mockResolvedValue(mockTurnResponse);

    renderWithQuery(
      <InterviewPage
        session={sampleActiveSession}
        onSession={onSession}
        onFinished={vi.fn()}
      />
    );

    const textarea = screen.getByPlaceholderText("Take your time — structure your answer before submitting.");
    fireEvent.change(textarea, {
      target: {
        value: "I would implement a tiered token-bucket algorithm per creator tier with fallback queuing.",
      },
    });

    const submitButton = screen.getByText("Submit Answer");
    fireEvent.click(submitButton);

    await waitFor(() => {
      expect(v2Api.submitAnswer).toHaveBeenCalledWith(
        "sess_v2_active",
        "I would implement a tiered token-bucket algorithm per creator tier with fallback queuing.",
        expect.any(String)
      );
      expect(onSession).toHaveBeenCalledWith(
        expect.objectContaining({
          turns: expect.arrayContaining([
            expect.objectContaining({
              question_text: "How would you measure the success of this rate-limiting mechanism?",
            }),
          ]),
        })
      );
    });
  });

  it("GROUP I: a V2 5xx does NOT silently fall back to the V1 turn endpoint", async () => {
    const onSession = vi.fn();
    vi.spyOn(v2Api, "submitAnswer").mockRejectedValue(
      new FakeApiError("Internal error", 500, "internal_error")
    );
    const v1Spy = vi.spyOn(api, "submitAnswer");

    renderWithQuery(
      <InterviewPage session={sampleActiveSession} onSession={onSession} onFinished={vi.fn()} />
    );

    const textarea = screen.getByPlaceholderText(
      "Take your time — structure your answer before submitting."
    );
    fireEvent.change(textarea, { target: { value: "A concrete structured answer." } });
    fireEvent.click(screen.getByText("Submit Answer"));

    await waitFor(() => {
      expect(screen.getByText(/Retry Turn/i)).toBeDefined();
    });
    expect(v1Spy).not.toHaveBeenCalled();
  });

  it("GROUP I: a disabled V2 engine (403) DOES fall back to V1", async () => {
    const onSession = vi.fn();
    vi.spyOn(v2Api, "submitAnswer").mockRejectedValue(
      new FakeApiError("V2 disabled", 403, "v2_not_enabled")
    );
    const v1Spy = vi.spyOn(api, "submitAnswer").mockResolvedValue({
      session: { ...sampleActiveSession, current_index: 2 },
      next_turn: { question_text: "V1 follow-up question", turn_type: "main" },
      finished: false,
    } as any);

    renderWithQuery(
      <InterviewPage session={sampleActiveSession} onSession={onSession} onFinished={vi.fn()} />
    );

    fireEvent.change(
      screen.getByPlaceholderText("Take your time — structure your answer before submitting."),
      { target: { value: "Another concrete structured answer." } }
    );
    fireEvent.click(screen.getByText("Submit Answer"));

    await waitFor(() => {
      expect(v1Spy).toHaveBeenCalledWith("sess_v2_active", "Another concrete structured answer.");
    });
  });

  it("GROUP F1: the Retry Turn button reuses the same client_turn_id", async () => {
    const spy = vi
      .spyOn(v2Api, "submitAnswer")
      .mockRejectedValueOnce(new FakeApiError("boom", 500))
      .mockResolvedValueOnce({
        turn_accepted: true,
        client_turn_id: null,
        turn_index: 1,
        session: { ...sampleActiveSession } as any,
        next_question: "Next question after retry",
        next_question_id: null,
        next_turn_type: "main",
        is_finished: false,
        termination_reason: null,
        status_message: "ok",
      } as V2TurnResponse);

    renderWithQuery(
      <InterviewPage session={sampleActiveSession} onSession={vi.fn()} onFinished={vi.fn()} />
    );

    fireEvent.change(
      screen.getByPlaceholderText("Take your time — structure your answer before submitting."),
      { target: { value: "Answer that will need a retry." } }
    );
    fireEvent.click(screen.getByText("Submit Answer"));

    await waitFor(() => expect(screen.getByText(/Retry Turn/i)).toBeDefined());
    fireEvent.click(screen.getByText(/Retry Turn/i));

    await waitFor(() => expect(spy).toHaveBeenCalledTimes(2));
    const firstCtid = spy.mock.calls[0][2];
    const secondCtid = spy.mock.calls[1][2];
    expect(firstCtid).toBeTruthy();
    expect(secondCtid).toBe(firstCtid);
  });

  it("displays progressive text-mode loading states during turn submission via SSE events", async () => {
    let resolveTurn!: (res: V2TurnResponse) => void;
    const turnPromise = new Promise<V2TurnResponse>((resolve) => {
      resolveTurn = resolve;
    });

    vi.spyOn(v2Api, "submitAnswer").mockImplementation(() => turnPromise);

    renderWithQuery(
      <InterviewPage session={sampleActiveSession} onSession={vi.fn()} onFinished={vi.fn()} />
    );

    const textarea = screen.getByPlaceholderText(
      "Take your time — structure your answer before submitting."
    );
    fireEvent.change(textarea, { target: { value: "My structured answer for LinkedIn notifications." } });
    fireEvent.click(screen.getByText("Submit Answer"));

    // Initial state upon submission
    expect(screen.getAllByText(/Analyzing your answer\.\.\./i).length).toBeGreaterThan(0);

    // Event: Planning next question
    act(() => {
      window.dispatchEvent(
        new CustomEvent("sse", {
          detail: {
            event: "status",
            session_id: "sess_v2_active",
            status: "planning",
            message: "Planning next question...",
            progress: 0.3,
          },
        })
      );
    });
    await waitFor(() => {
      expect(screen.getAllByText(/Planning the next question\.\.\./i).length).toBeGreaterThan(0);
    });

    // Event: Question generating
    act(() => {
      window.dispatchEvent(
        new CustomEvent("sse", {
          detail: {
            event: "question.generating",
            session_id: "sess_v2_active",
            turn_index: 2,
          },
        })
      );
    });
    await waitFor(() => {
      expect(screen.getAllByText(/Preparing your next question\.\.\./i).length).toBeGreaterThan(0);
    });

    // Event: Question validating
    act(() => {
      window.dispatchEvent(
        new CustomEvent("sse", {
          detail: {
            event: "question.validating",
            session_id: "sess_v2_active",
            turn_index: 2,
            attempt: 1,
          },
        })
      );
    });
    await waitFor(() => {
      expect(screen.getAllByText(/Validating question\.\.\./i).length).toBeGreaterThan(0);
    });

    // Event: Question complete
    act(() => {
      window.dispatchEvent(
        new CustomEvent("sse", {
          detail: {
            event: "question.complete",
            session_id: "sess_v2_active",
            turn_index: 2,
            question_text: "What counter-metrics would you track?",
          },
        })
      );
    });
    await waitFor(() => {
      expect(screen.getAllByText(/Next question ready/i).length).toBeGreaterThan(0);
    });

    // Resolve synchronous mutation
    resolveTurn({
      turn_accepted: true,
      client_turn_id: null,
      turn_index: 2,
      session: {
        ...sampleActiveSession,
        current_index: 2,
        total_turns_completed: 2,
      } as any,
      next_question: "What counter-metrics would you track?",
      next_question_id: "q_next_3",
      next_turn_type: "main",
      is_finished: false,
      termination_reason: null,
      status_message: "Turn accepted",
    });

    // Progress indicator resolves and settles cleanly
    await waitFor(() => {
      expect(screen.getByText("Submit Answer")).toBeDefined();
    });
  });

  it("handles submission error and resets loading progress state", async () => {
    let rejectTurn!: (err: Error) => void;
    const turnPromise = new Promise<V2TurnResponse>((_, reject) => {
      rejectTurn = reject;
    });

    vi.spyOn(v2Api, "submitAnswer").mockImplementation(() => turnPromise);

    renderWithQuery(
      <InterviewPage session={sampleActiveSession} onSession={vi.fn()} onFinished={vi.fn()} />
    );

    const textarea = screen.getByPlaceholderText(
      "Take your time — structure your answer before submitting."
    );
    fireEvent.change(textarea, { target: { value: "Answer that will encounter error." } });
    fireEvent.click(screen.getByText("Submit Answer"));

    expect(screen.getAllByText(/Analyzing your answer\.\.\./i).length).toBeGreaterThan(0);

    // Reject the mutation
    rejectTurn(new FakeApiError("Network timeout", 500));

    await waitFor(() => {
      expect(screen.getByText(/Retry Turn/i)).toBeDefined();
      expect(screen.getByText("Submit Answer")).toBeDefined();
    });
  });
});
