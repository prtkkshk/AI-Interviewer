import { render, screen, fireEvent, waitFor, act } from "@testing-library/react";
import { describe, expect, it, vi, beforeEach } from "vitest";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode, useState } from "react";
import { InterviewPage } from "../pages/InterviewPage";
import { api, v2Api } from "../api/client";
import type { SessionOut, V2TurnResponse } from "../types/api";

/**
 * Regression coverage for the "text-mode Submit button permanently stuck on
 * Loading question…" bug.
 *
 * Root cause: the opening-question bootstrap was fired via the SAME
 * `useMutation` (`submitTextTurn`) whose `isPending` gates `canSend` / the
 * button label, and it was fired from a `useEffect`. Under React 18 StrictMode
 * (which the real app runs under) a mutation fired from an effect leaves its
 * observer's `isPending` stuck `true` forever even though `onSuccess` /
 * `onSettled` run — so the composer read "loading the first question" as
 * "cannot submit an answer".
 *
 * Every test here renders inside <StrictMode> so the bug's real conditions are
 * exercised.
 */

class FakeApiError extends Error {
  code?: string;
  status?: number;
  constructor(message: string, status?: number, code?: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

const FRESH_SESSION: SessionOut = {
  id: "sess_bootstrap",
  role: "pm",
  mode: "product_sense",
  status: "in_progress",
  target_turns: 6,
  answered_count: 0,
  current_index: 0,
  model_name: "v2-engine",
  created_at: new Date().toISOString(),
  started_at: new Date().toISOString(),
  ended_at: null,
  depth: "medium",
  difficulty_label: "standard",
  modality: "text",
  target_duration_minutes: 35,
  status_message: "Turn 1",
  turns: [],
  revealed_findings: [],
};

const v2Session = {
  id: "sess_bootstrap",
  status: "in_progress",
  role: "pm",
  mode: "product_sense",
  depth: "medium",
  difficulty_label: "standard",
  modality: "text",
  target_duration_minutes: 35,
  current_turn_index: 0,
  total_turns_completed: 0,
  max_turns: 6,
  status_message: "Turn 1",
  created_at: new Date().toISOString(),
  started_at: new Date().toISOString(),
  ended_at: null,
};

const bootstrapResponse: V2TurnResponse = {
  turn_accepted: true,
  client_turn_id: null,
  turn_index: 0,
  session: v2Session as any,
  next_question: "What product do you admire most, and why?",
  next_question_id: "q1",
  next_turn_type: "main",
  is_finished: false,
  termination_reason: null,
  status_message: "ok",
};

function turnResponse(nextQuestion: string): V2TurnResponse {
  return {
    ...bootstrapResponse,
    turn_index: 1,
    next_question: nextQuestion,
    next_question_id: "q2",
  };
}

const PLACEHOLDER = "Take your time — structure your answer before submitting.";

/**
 * Mirrors App.tsx: holds `session` in state and feeds `onSession` back in so a
 * successful turn re-renders InterviewPage with the grown turns list.
 */
function Harness({ initial }: { initial: SessionOut }) {
  const [session, setSession] = useState<SessionOut>(initial);
  return (
    <InterviewPage
      session={session}
      onSession={setSession}
      onFinished={setSession as any}
    />
  );
}

function renderInterview(initial: SessionOut = FRESH_SESSION) {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  });
  return render(
    <StrictMode>
      <QueryClientProvider client={queryClient}>
        <Harness initial={initial} />
      </QueryClientProvider>
    </StrictMode>
  );
}

const submitButton = () =>
  screen.getByRole("button", {
    name: /Submit Answer|Loading question|Analyzing your answer/i,
  }) as HTMLButtonElement;

beforeEach(() => {
  sessionStorage.clear();
  localStorage.clear();
  vi.restoreAllMocks();
});

describe("Text mode: bootstrap → submit lifecycle (StrictMode)", () => {
  it("1. first question loads and the Submit button is NOT permanently loading", async () => {
    vi.spyOn(v2Api, "submitAnswer").mockResolvedValue(bootstrapResponse);

    renderInterview();

    await waitFor(() =>
      expect(
        screen.getByText("What product do you admire most, and why?")
      ).toBeDefined()
    );

    // The button must have settled back to the idle "Submit Answer" label —
    // never stuck on a loading label.
    await waitFor(() => {
      expect(submitButton().textContent).toBe("Submit Answer");
    });
  });

  it("2. typing an answer enables the Submit button", async () => {
    vi.spyOn(v2Api, "submitAnswer").mockResolvedValue(bootstrapResponse);

    renderInterview();
    await screen.findByText("What product do you admire most, and why?");
    await waitFor(() => expect(submitButton().textContent).toBe("Submit Answer"));

    // Empty draft -> disabled
    expect(submitButton().disabled).toBe(true);

    fireEvent.change(screen.getByPlaceholderText(PLACEHOLDER), {
      target: { value: "I admire Figma for its multiplayer-first architecture." },
    });

    expect(submitButton().disabled).toBe(false);
    expect(submitButton().textContent).toBe("Submit Answer");
  });

  it("3. clicking Submit disables the button while the request is pending (no double submit)", async () => {
    let resolveTurn!: (r: V2TurnResponse) => void;
    const pending = new Promise<V2TurnResponse>((r) => (resolveTurn = r));
    const spy = vi
      .spyOn(v2Api, "submitAnswer")
      .mockResolvedValueOnce(bootstrapResponse) // bootstrap
      .mockImplementationOnce(() => pending); // candidate turn

    renderInterview();
    await screen.findByText("What product do you admire most, and why?");
    await waitFor(() => expect(submitButton().textContent).toBe("Submit Answer"));

    fireEvent.change(screen.getByPlaceholderText(PLACEHOLDER), {
      target: { value: "A concrete, structured answer about the product." },
    });
    fireEvent.click(submitButton());

    await waitFor(() => expect(submitButton().disabled).toBe(true));
    expect(submitButton().textContent).not.toBe("Submit Answer");

    // A second click while pending must not fire another request.
    fireEvent.click(submitButton());
    // bootstrap + exactly one candidate submission
    expect(spy).toHaveBeenCalledTimes(2);

    await act(async () => {
      resolveTurn(turnResponse("How would you measure its success?"));
    });
  });

  it("4. after a successful turn the loading state resets and the next answer can be submitted", async () => {
    vi.spyOn(v2Api, "submitAnswer")
      .mockResolvedValueOnce(bootstrapResponse)
      .mockResolvedValueOnce(turnResponse("How would you measure its success?"));

    renderInterview();
    await screen.findByText("What product do you admire most, and why?");
    await waitFor(() => expect(submitButton().textContent).toBe("Submit Answer"));

    fireEvent.change(screen.getByPlaceholderText(PLACEHOLDER), {
      target: { value: "First structured answer." },
    });
    fireEvent.click(submitButton());

    // Next question arrives
    await screen.findByText("How would you measure its success?");

    // Button reset + draft cleared
    await waitFor(() => {
      expect(submitButton().textContent).toBe("Submit Answer");
      expect(submitButton().disabled).toBe(true); // draft was cleared
    });

    // The candidate can answer again
    fireEvent.change(screen.getByPlaceholderText(PLACEHOLDER), {
      target: { value: "Second structured answer about metrics." },
    });
    expect(submitButton().disabled).toBe(false);
    expect(submitButton().textContent).toBe("Submit Answer");
  });

  it("5. a failed turn keeps the typed answer and lets the candidate retry", async () => {
    vi.spyOn(v2Api, "submitAnswer")
      .mockResolvedValueOnce(bootstrapResponse)
      .mockRejectedValueOnce(new FakeApiError("Network timeout", 500))
      .mockResolvedValueOnce(turnResponse("Good — follow-up question."));
    const v1Spy = vi.spyOn(api, "submitAnswer");

    renderInterview();
    await screen.findByText("What product do you admire most, and why?");
    await waitFor(() => expect(submitButton().textContent).toBe("Submit Answer"));

    const answer = "An answer that will hit a transient server error.";
    fireEvent.change(screen.getByPlaceholderText(PLACEHOLDER), {
      target: { value: answer },
    });
    fireEvent.click(submitButton());

    // Error surfaces, draft preserved, button usable again
    await screen.findByText(/Retry Turn/i);
    expect((screen.getByPlaceholderText(PLACEHOLDER) as HTMLTextAreaElement).value).toBe(
      answer
    );
    await waitFor(() => {
      expect(submitButton().textContent).toBe("Submit Answer");
      expect(submitButton().disabled).toBe(false);
    });
    // A V2 5xx must NOT silently fall back to V1.
    expect(v1Spy).not.toHaveBeenCalled();

    // Retry works
    fireEvent.click(screen.getByText(/Retry Turn/i));
    await screen.findByText("Good — follow-up question.");
  });

  it("6. bootstrap loading state cannot leak into normal text-answer submission state", async () => {
    // Bootstrap resolves so the question is visible...
    vi.spyOn(v2Api, "submitAnswer").mockResolvedValue(bootstrapResponse);

    renderInterview();
    await screen.findByText("What product do you admire most, and why?");

    // ...and even though the bootstrap mutation observer may be left "pending"
    // by StrictMode, the candidate composer is fully usable: typing enables the
    // Submit button and its label is the idle one.
    await waitFor(() => expect(submitButton().textContent).toBe("Submit Answer"));
    expect(submitButton().disabled).toBe(true);

    fireEvent.change(screen.getByPlaceholderText(PLACEHOLDER), {
      target: { value: "Answer proving the composer is not blocked by bootstrap." },
    });

    expect(submitButton().disabled).toBe(false);
    expect(submitButton().textContent).toBe("Submit Answer");

    // No "Loading your first question" indicator lingers once the question is up.
    expect(screen.queryByText(/Loading your first question/i)).toBeNull();
  });

  it("bootstrap failure shows a retry affordance and never blocks the composer permanently", async () => {
    vi.spyOn(v2Api, "submitAnswer")
      .mockRejectedValueOnce(new FakeApiError("engine boom", 500))
      .mockResolvedValueOnce(bootstrapResponse);

    renderInterview();

    const retry = await screen.findByRole("button", {
      name: /Retry loading question/i,
    });
    fireEvent.click(retry);

    await screen.findByText("What product do you admire most, and why?");
    await waitFor(() => expect(submitButton().textContent).toBe("Submit Answer"));

    fireEvent.change(screen.getByPlaceholderText(PLACEHOLDER), {
      target: { value: "Answer after a recovered bootstrap." },
    });
    expect(submitButton().disabled).toBe(false);
  });
});
