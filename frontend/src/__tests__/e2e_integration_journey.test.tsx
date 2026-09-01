import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { describe, expect, it, vi, beforeEach } from "vitest";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import App from "../App";
import { api, v2Api } from "../api/client";
import * as AuthContextModule from "../AuthContext";
import type {
  EvaluationReportResponse,
  ProfileResponse,
  SessionHistoryResponse,
  SessionOut,
  V2SessionResponse,
  V2TurnResponse,
} from "../types/api";

function renderApp() {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <App />
    </QueryClientProvider>
  );
}

describe("End-to-End Phase 8 Integration Verification Suite", () => {
  const mockUser = {
    id: "u_test_123",
    email: "candidate@example.com",
    display_name: "Candidate",
    created_at: new Date().toISOString(),
  };

  const sampleProfileResponse: ProfileResponse = {
    id: "prof_e2e_1",
    user_id: "u_test_123",
    version: 1,
    is_approved: false,
    structured_profile: {
      role_target: "Associate Product Manager",
      resume_evidence: [
        {
          id: "re_1",
          claim: "Led growth squad to increase activation rate by 18%",
          kind: "internship",
          period: "Summer 2024",
          metrics: [{ name: "Activation", delta: "+18%" }],
        },
      ],
      jd_emphasis: ["Product Analytics", "A/B Testing"],
      skills: ["SQL", "User Research", "Roadmapping"],
    },
  };

  const sampleV2SessionResponse: V2SessionResponse = {
    id: "sess_v2_e2e_100",
    status: "in_progress",
    role: "pm",
    mode: "standard",
    depth: "short",
    difficulty_label: "standard",
    modality: "text",
    target_duration_minutes: 20,
    current_turn_index: 0,
    total_turns_completed: 0,
    max_turns: 6,
    status_message: "Turn 1 of 6",
    created_at: new Date().toISOString(),
    started_at: new Date().toISOString(),
    ended_at: null,
    turns: [
      {
        id: "t_0",
        index: 0,
        turn_type: "main",
        question_text: "How would you design an onboarding experience for first-time users?",
        answer_text: null,
        asked_at: new Date().toISOString(),
        answered_at: null,
      },
    ],
  };

  const sampleSucceededEvaluation: EvaluationReportResponse = {
    status: "succeeded",
    progress: 100,
    results: [
      {
        dimension: "Problem Framing & Empathy",
        score: 5,
        confidence: "high",
        abstained: false,
        rationale: "Clearly scoped user needs and structured tradeoffs.",
        evidence: [
          {
            quote: "I would start by understanding the unique pain points of first-time users.",
            turn_id: "t_1",
            verified: true,
            match_ratio: 1.0,
          },
        ],
      },
      {
        dimension: "Execution & Tradeoffs",
        score: 4,
        confidence: "high",
        abstained: false,
        rationale: "Good analytical rigor on feature prioritization.",
        evidence: [
          {
            quote: "Prioritize onboarding friction reduction before scaling marketing.",
            turn_id: "t_2",
            verified: true,
            match_ratio: 1.0,
          },
        ],
      },
      {
        dimension: "Technical Depth",
        score: null,
        confidence: "low",
        abstained: true,
        rationale: "Infrastructure nuances were not deeply probed.",
        evidence: [],
      },
    ],
    guardrails: [
      {
        type: "contradiction",
        severity: "info",
        message: "Verify specific metrics on activation growth rate.",
        advice: "Have details ready on sample sizes and experimentation timeline.",
      },
    ],
  };

  beforeEach(() => {
    localStorage.clear();
    vi.clearAllMocks();
    vi.spyOn(AuthContextModule, "useAuth").mockReturnValue({
      user: mockUser,
      setUser: vi.fn(),
    });
    vi.spyOn(api, "llmHealth").mockResolvedValue({
      ok: true,
      reachable: true,
      model: "mock-model",
    });
  });

  /* -------------------------------------------------------------------------
   * Scenario 1: Complete Text Interview Journey
   * Start -> Readiness -> Interview (Turns) -> Done (Evaluation & Report) -> Start Again
   * ------------------------------------------------------------------------- */
  it("Scenario 1: Complete Text Journey with turn submission, evaluation, and restart", async () => {
    // Mock V2 session creation
    vi.spyOn(v2Api, "createSession").mockResolvedValue(sampleV2SessionResponse);

    // Mock turn 1 response
    const turn1Response: V2TurnResponse = {
      turn_accepted: true,
      client_turn_id: null,
      turn_index: 0,
      session: {
        ...sampleV2SessionResponse,
        current_turn_index: 1,
        total_turns_completed: 1,
        status_message: "Turn 2 of 6",
        turns: [
          {
            id: "t_0",
            index: 0,
            turn_type: "main",
            question_text: "How would you design an onboarding experience for first-time users?",
            answer_text: "I would start by understanding the unique pain points of first-time users.",
            asked_at: new Date().toISOString(),
            answered_at: new Date().toISOString(),
          },
          {
            id: "t_1",
            index: 1,
            turn_type: "pushback",
            question_text: "How would you measure the success of this onboarding flow?",
            answer_text: null,
            asked_at: new Date().toISOString(),
            answered_at: null,
          },
        ],
      },
      next_question: "How would you measure the success of this onboarding flow?",
      next_question_id: "q_2",
      next_turn_type: "pushback",
      is_finished: false,
      termination_reason: null,
      status_message: "Turn accepted",
    };

    // Mock turn 2 response (final turn)
    const turn2Response: V2TurnResponse = {
      turn_accepted: true,
      client_turn_id: null,
      turn_index: 1,
      session: {
        ...sampleV2SessionResponse,
        status: "completed",
        current_turn_index: 2,
        total_turns_completed: 2,
        status_message: "Interview complete",
        ended_at: new Date().toISOString(),
        turns: [
          {
            id: "t_0",
            index: 0,
            turn_type: "main",
            question_text: "How would you design an onboarding experience for first-time users?",
            answer_text: "I would start by understanding the unique pain points of first-time users.",
            asked_at: new Date().toISOString(),
            answered_at: new Date().toISOString(),
          },
          {
            id: "t_1",
            index: 1,
            turn_type: "pushback",
            question_text: "How would you measure the success of this onboarding flow?",
            answer_text: "Prioritize onboarding friction reduction before scaling marketing.",
            asked_at: new Date().toISOString(),
            answered_at: new Date().toISOString(),
          },
        ],
      },
      next_question: null,
      next_question_id: null,
      next_turn_type: null,
      is_finished: true,
      termination_reason: "evidence_sufficient",
      status_message: "Interview finished",
    };

    vi.spyOn(v2Api, "submitAnswer")
      .mockResolvedValueOnce(turn1Response)
      .mockResolvedValueOnce(turn2Response);

    vi.spyOn(v2Api, "completeSession").mockResolvedValue({
      ...sampleV2SessionResponse,
      status: "completed",
      termination_reason: "evidence_sufficient",
    });

    vi.spyOn(v2Api, "getEvaluation").mockResolvedValue(sampleSucceededEvaluation);

    renderApp();

    // 1. StartPage: Select AI PM, Behavioral mode, Short depth, Hard difficulty, Text modality
    expect(screen.getByRole("heading", { name: "Interview Setup" })).toBeDefined();

    fireEvent.click(screen.getByText("AI Product Manager"));
    fireEvent.click(screen.getByText("Behavioral"));
    fireEvent.click(screen.getByText("Short"));
    fireEvent.click(screen.getByText("Hard"));
    fireEvent.click(screen.getByText("Text"));

    // Continue to Readiness
    fireEvent.click(screen.getByText("Continue to Readiness Check"));

    // 2. ReadinessPage: Verify configuration and begin
    expect(screen.getByRole("heading", { name: "Ready to Begin" })).toBeDefined();
    expect(screen.getByText("AI Product Manager")).toBeDefined();
    expect(screen.getByText("Behavioral")).toBeDefined();
    expect(screen.getByText("Short (~20 min)")).toBeDefined();
    expect(screen.getByText("hard")).toBeDefined();

    fireEvent.click(screen.getByText("I'm Ready — Begin Interview"));

    await waitFor(() => {
      expect(v2Api.createSession).toHaveBeenCalledWith({
        role: "ai_pm",
        mode: "behavioral",
        depth: "short",
        starting_difficulty: "hard",
        modality: "text",
        profile_id: null,
        jd_text: null,
      });
      expect(localStorage.getItem("aic_active_session_id")).toBe("sess_v2_e2e_100");
    });

    // 3. InterviewPage: Submit answer for Turn 1
    const answerInput = screen.getByPlaceholderText(
      "Take your time — structure your answer before submitting."
    );
    fireEvent.change(answerInput, {
      target: {
        value: "I would start by understanding the unique pain points of first-time users.",
      },
    });

    fireEvent.click(screen.getByText("Submit Answer"));

    await waitFor(() => {
      expect(v2Api.submitAnswer).toHaveBeenCalledWith(
        "sess_v2_e2e_100",
        "I would start by understanding the unique pain points of first-time users.",
        expect.any(String)
      );
      expect(
        screen.getByText("How would you measure the success of this onboarding flow?")
      ).toBeDefined();
    });

    // 4. InterviewPage: Submit answer for Turn 2 (completes interview)
    fireEvent.change(answerInput, {
      target: {
        value: "Prioritize onboarding friction reduction before scaling marketing.",
      },
    });

    fireEvent.click(screen.getByText("Submit Answer"));

    // 5. DonePage: Evaluation report is displayed
    await waitFor(() => {
      expect(screen.getByText("Performance & Evaluation Report")).toBeDefined();
      expect(screen.getByText("Overall Performance")).toBeDefined();
      expect(screen.getByText("4.5")).toBeDefined(); // (5 + 4) / 2 = 4.5
      expect(screen.getByText("Outstanding")).toBeDefined();
    });

    // Verify verified quotes and abstained dimension
    expect(
      screen.getAllByText(
        /"I would start by understanding the unique pain points of first-time users."/
      ).length
    ).toBeGreaterThan(0);
    expect(screen.getAllByText("Technical Depth").length).toBeGreaterThan(0);

    // 6. DonePage: Start Another Interview cleanly resets active session
    const restartBtn = screen.getByText("Start Another Interview");
    fireEvent.click(restartBtn);

    expect(localStorage.getItem("aic_active_session_id")).toBeNull();
    expect(screen.getByRole("heading", { name: "Interview Setup" })).toBeDefined();
  });

  /* -------------------------------------------------------------------------
   * Scenario 2: Complete Voice Journey with Resume/JD & Explicit Profile Approval
   * Start -> Profile Review & Approval -> Readiness (Mic Test) -> Voice Turn -> Done
   * ------------------------------------------------------------------------- */
  it("Scenario 2: Complete Voice Journey with profile extraction, approval gate, and hardware check", async () => {
    vi.spyOn(api, "createProfile").mockResolvedValue(sampleProfileResponse);
    vi.spyOn(api, "updateProfile").mockResolvedValue(sampleProfileResponse);
    vi.spyOn(api, "approveProfile").mockResolvedValue({
      ...sampleProfileResponse,
      is_approved: true,
    });

    const voiceV2Session: V2SessionResponse = {
      ...sampleV2SessionResponse,
      id: "sess_v2_voice_200",
      modality: "voice",
    };

    vi.spyOn(v2Api, "createSession").mockResolvedValue(voiceV2Session);
    vi.spyOn(v2Api, "getEvaluation").mockResolvedValue(sampleSucceededEvaluation);

    // Mock navigator.mediaDevices for mic test
    const mockStop = vi.fn();
    const mockGetTracks = vi.fn().mockReturnValue([{ stop: mockStop }]);
    Object.defineProperty(window.navigator, "mediaDevices", {
      value: {
        getUserMedia: vi.fn().mockResolvedValue({ getTracks: mockGetTracks }),
      },
      writable: true,
      configurable: true,
    });

    renderApp();

    // 1. Add Resume & JD on StartPage
    fireEvent.click(screen.getByText("+ Add Resume / JD"));
    const resumeArea = screen.getByPlaceholderText(
      "Paste your resume experience and project claims..."
    );
    const jdArea = screen.getByPlaceholderText(
      "Paste the job description or role requirements..."
    );

    fireEvent.change(resumeArea, {
      target: { value: "Led growth squad to increase activation rate by 18%." },
    });
    fireEvent.change(jdArea, {
      target: { value: "Looking for an APM with A/B testing background." },
    });

    fireEvent.click(screen.getByText("Extract & Review Profile"));

    await waitFor(() => {
      expect(api.createProfile).toHaveBeenCalledWith(
        "Led growth squad to increase activation rate by 18%.",
        "Looking for an APM with A/B testing background."
      );
    });

    // 2. ProfilePage: Review and Explicit Approval Gate
    expect(screen.getByRole("heading", { name: "Review Candidate Profile" })).toBeDefined();
    expect(
      screen.getByDisplayValue("Led growth squad to increase activation rate by 18%")
    ).toBeDefined();

    const approveButton = screen.getByText("Explicitly Approve & Continue to Readiness");
    // Initially disabled until confirmed
    expect(approveButton).toHaveProperty("disabled", true);

    const confirmCheckbox = screen.getByRole("checkbox", {
      name: /I confirm and approve this profile snapshot/i,
    });
    fireEvent.click(confirmCheckbox);
    expect(approveButton).toHaveProperty("disabled", false);

    fireEvent.click(approveButton);

    await waitFor(() => {
      expect(api.updateProfile).toHaveBeenCalledWith("prof_e2e_1", expect.anything());
      expect(api.approveProfile).toHaveBeenCalledWith("prof_e2e_1");
    });

    // 3. ReadinessPage: Verify approved badge and test mic
    expect(screen.getByRole("heading", { name: "Ready to Begin" })).toBeDefined();
    expect(screen.getByText("Approved Snapshot")).toBeDefined();

    const testMicBtn = screen.getByText("Test Mic");
    fireEvent.click(testMicBtn);

    await waitFor(() => {
      expect(screen.getByText("Microphone OK ✓")).toBeDefined();
    });

    // Begin Interview
    fireEvent.click(screen.getByText("I'm Ready — Begin Interview"));

    await waitFor(() => {
      expect(v2Api.createSession).toHaveBeenCalledWith(
        expect.objectContaining({
          modality: "voice",
          profile_id: "prof_e2e_1",
        })
      );
      expect(screen.getByText("Modality: voice")).toBeDefined();
    });
  });

  /* -------------------------------------------------------------------------
   * Scenario 3: Mid-Session Voice <-> Text Switching
   * ------------------------------------------------------------------------- */
  it("Scenario 3: Smoothly switches between Voice and Text mode mid-session", async () => {
    const sessionWithTurn: SessionOut = {
      id: "sess_switch_300",
      role: "pm",
      mode: "standard",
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
      modality: "voice",
      turns: [
        {
          id: "t_0",
          index: 0,
          turn_type: "main",
          question_text: "How would you improve Google Maps for tourists?",
          answer_text: null,
          asked_at: new Date().toISOString(),
          answered_at: null,
        },
      ],
      revealed_findings: [],
    };

    localStorage.setItem("aic_active_session_id", "sess_switch_300");
    vi.spyOn(api, "getSession").mockResolvedValue(sessionWithTurn);

    renderApp();

    await waitFor(() => {
      // The current question is shown in the transcript (its last item); the
      // slim voice bar no longer repeats it, so a single match is expected.
      expect(
        screen.getAllByText("How would you improve Google Maps for tourists?").length
      ).toBeGreaterThan(0);
      expect(screen.getByText("Modality: voice")).toBeDefined();
    });

    // Switch from Voice to Text mode using header toggle
    const textModeRadios = screen.getAllByRole("radio", { name: "Text" });
    fireEvent.click(textModeRadios[0]);

    expect(screen.getByText("Modality: text")).toBeDefined();
    expect(
      screen.getByPlaceholderText("Take your time — structure your answer before submitting.")
    ).toBeDefined();

    // Switch back to Voice mode
    const voiceModeRadios = screen.getAllByRole("radio", { name: "Voice" });
    fireEvent.click(voiceModeRadios[0]);

    expect(screen.getByText("Modality: voice")).toBeDefined();
  });

  /* -------------------------------------------------------------------------
   * Scenario 4: Pause and Resume Lifecycle
   * ------------------------------------------------------------------------- */
  it("Scenario 4: Handles Pause and Resume without losing session state or draft", async () => {
    const activeSession: SessionOut = {
      id: "sess_pause_400",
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
      turns: [
        {
          id: "t_0",
          index: 0,
          turn_type: "main",
          question_text: "How would you design Spotify for kids?",
          answer_text: "Focus on parent-controlled content curation.",
          asked_at: new Date().toISOString(),
          answered_at: new Date().toISOString(),
        },
        {
          id: "t_1",
          index: 1,
          turn_type: "pushback",
          question_text: "What if parents want to co-listen with differing musical tastes?",
          answer_text: null,
          asked_at: new Date().toISOString(),
          answered_at: null,
        },
      ],
      revealed_findings: [],
    };

    localStorage.setItem("aic_active_session_id", "sess_pause_400");
    vi.spyOn(api, "getSession").mockResolvedValue(activeSession);

    const pausedV2Session: V2SessionResponse = {
      id: "sess_pause_400",
      status: "paused",
      role: "pm",
      mode: "product_sense",
      depth: "medium",
      difficulty_label: "standard",
      modality: "text",
      target_duration_minutes: 35,
      current_turn_index: 1,
      total_turns_completed: 1,
      max_turns: 6,
      status_message: "Session paused",
      created_at: new Date().toISOString(),
      started_at: new Date().toISOString(),
      ended_at: null,
    };

    const resumedV2Session: V2SessionResponse = {
      ...pausedV2Session,
      status: "in_progress",
      status_message: "Session resumed",
    };

    vi.spyOn(v2Api, "pauseSession").mockResolvedValue({
      session: pausedV2Session,
      paused_at: new Date().toISOString(),
      status_message: "Session paused.",
    });

    vi.spyOn(v2Api, "resumeSession").mockResolvedValue({
      session: resumedV2Session,
      resumed_at: new Date().toISOString(),
      status_message: "Session resumed.",
    });

    renderApp();

    await waitFor(() => {
      expect(
        screen.getByText("What if parents want to co-listen with differing musical tastes?")
      ).toBeDefined();
    });

    // 1. Click Pause
    fireEvent.click(screen.getByRole("button", { name: /Pause/i }));

    await waitFor(() => {
      expect(v2Api.pauseSession).toHaveBeenCalledWith("sess_pause_400");
      expect(screen.getByText("Interview Paused")).toBeDefined();
    });

    // 2. Click Resume
    fireEvent.click(screen.getByRole("button", { name: "Resume Interview" }));

    await waitFor(() => {
      expect(v2Api.resumeSession).toHaveBeenCalledWith("sess_pause_400");
      expect(screen.queryByText("Interview Paused")).toBeNull();
    });
  });

  /* -------------------------------------------------------------------------
   * Scenario 5: End Early Journey
   * ------------------------------------------------------------------------- */
  it("Scenario 5: Candidate initiates End Early, confirms in modal, and views Concluded Early report", async () => {
    const activeSession: SessionOut = {
      id: "sess_end_early_500",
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
      turns: [
        {
          id: "t_0",
          index: 0,
          turn_type: "main",
          question_text: "How would you design a drone delivery service?",
          answer_text: "I would target rural medical supplies with high urgency.",
          asked_at: new Date().toISOString(),
          answered_at: new Date().toISOString(),
        },
      ],
      revealed_findings: [],
    };

    localStorage.setItem("aic_active_session_id", "sess_end_early_500");
    vi.spyOn(api, "getSession").mockResolvedValue(activeSession);

    const endedV2Session: V2SessionResponse = {
      id: "sess_end_early_500",
      status: "completed",
      role: "pm",
      mode: "product_sense",
      depth: "medium",
      difficulty_label: "standard",
      modality: "text",
      target_duration_minutes: 35,
      current_turn_index: 1,
      total_turns_completed: 1,
      max_turns: 6,
      status_message: "Interview ended early",
      created_at: new Date().toISOString(),
      started_at: new Date().toISOString(),
      ended_at: new Date().toISOString(),
      termination_reason: "candidate_ended",
    };

    vi.spyOn(v2Api, "endSession").mockResolvedValue({
      session: endedV2Session,
      ended_at: new Date().toISOString(),
      termination_reason: "candidate_ended",
      status_message: "Interview ended at your request.",
    });

    vi.spyOn(v2Api, "getEvaluation").mockResolvedValue(sampleSucceededEvaluation);

    renderApp();

    await waitFor(() => {
      expect(screen.getByText("How would you design a drone delivery service?")).toBeDefined();
    });

    // 1. Click End early -> opens modal
    fireEvent.click(screen.getByRole("button", { name: /End interview early/i }));
    expect(screen.getByRole("dialog")).toBeDefined();
    expect(screen.getByText("End Interview Early?")).toBeDefined();

    // 2. Confirm in modal
    fireEvent.click(screen.getByRole("button", { name: "Yes, End Interview" }));

    await waitFor(() => {
      expect(v2Api.endSession).toHaveBeenCalledWith("sess_end_early_500", "candidate_ended");
      expect(screen.getByText("Interview Concluded Early")).toBeDefined();
      expect(screen.getByText("Concluded Early")).toBeDefined();
    });
  });

  /* -------------------------------------------------------------------------
   * Scenario 6: Evaluation Failure and Retry Flow
   * ------------------------------------------------------------------------- */
  it("Scenario 6: Displays evaluation failure state and successfully recovers upon retry", async () => {
    const completedSession: SessionOut = {
      id: "sess_eval_fail_600",
      role: "pm",
      mode: "standard",
      status: "completed",
      target_turns: 6,
      answered_count: 2,
      current_index: 2,
      model_name: "v2-engine",
      created_at: new Date().toISOString(),
      started_at: new Date().toISOString(),
      ended_at: new Date().toISOString(),
      turns: [],
      revealed_findings: [],
    };

    localStorage.setItem("aic_active_session_id", "sess_eval_fail_600");
    vi.spyOn(api, "getSession").mockResolvedValue(completedSession);

    // First call returns failed, second call returns succeeded
    vi.spyOn(v2Api, "getEvaluation")
      .mockResolvedValueOnce({
        status: "failed",
        progress: 0,
        results: [],
        guardrails: [],
      })
      .mockResolvedValueOnce(sampleSucceededEvaluation);

    vi.spyOn(v2Api, "completeSession").mockResolvedValue({
      ...sampleV2SessionResponse,
      id: "sess_eval_fail_600",
      status: "completed",
    });

    renderApp();

    // Wait for failure state
    await waitFor(() => {
      expect(screen.getByText("Evaluation Failed")).toBeDefined();
      expect(screen.getByText("Retry Evaluation")).toBeDefined();
    });

    // Click Retry
    fireEvent.click(screen.getByText("Retry Evaluation"));

    // Expect succeeded report after retry
    await waitFor(() => {
      expect(v2Api.completeSession).toHaveBeenCalledWith("sess_eval_fail_600");
      expect(screen.getByText("Performance & Evaluation Report")).toBeDefined();
      expect(screen.getByText("Key Strengths")).toBeDefined();
    });
  });

  /* -------------------------------------------------------------------------
   * Scenario 7: History Page Reopening Completed & In-Progress Sessions
   * ------------------------------------------------------------------------- */
  it("Scenario 7: Reopens past sessions from History and recovers session state cleanly", async () => {
    const historyData: SessionHistoryResponse = {
      items: [
        {
          id: "sess_hist_1",
          role: "pm",
          mode: "product_sense",
          status: "completed",
          evaluation_status: "succeeded",
          target_turns: 6,
          answered_count: 6,
          started_at: new Date(Date.now() - 3600000).toISOString(),
          ended_at: new Date().toISOString(),
        },
        {
          id: "sess_hist_2",
          role: "ai_pm",
          mode: "metrics",
          status: "in_progress",
          evaluation_status: null,
          target_turns: 6,
          answered_count: 2,
          started_at: new Date().toISOString(),
          ended_at: null,
        },
      ],
    };

    vi.spyOn(api, "getSessions").mockResolvedValue(historyData);
    vi.spyOn(v2Api, "getEvaluation").mockResolvedValue(sampleSucceededEvaluation);

    const fullCompletedSession: SessionOut = {
      id: "sess_hist_1",
      role: "pm",
      mode: "product_sense",
      status: "completed",
      target_turns: 6,
      answered_count: 6,
      current_index: 6,
      model_name: "v2-engine",
      created_at: new Date().toISOString(),
      started_at: new Date().toISOString(),
      ended_at: new Date().toISOString(),
      turns: [],
      revealed_findings: [],
    };

    vi.spyOn(api, "getSession").mockResolvedValue(fullCompletedSession);

    renderApp();

    // Navigate to History tab in header
    const historyNavBtn = screen.getByRole("button", { name: "History" });
    fireEvent.click(historyNavBtn);

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Interview History" })).toBeDefined();
      expect(screen.getByText("Product Sense Mode · 6 Turns")).toBeDefined();
      expect(screen.getByText("Execution / Metrics Mode · 6 Turns")).toBeDefined();
    });

    // Click "View Report" on completed session
    const viewReportButtons = screen.getAllByText("View Report");
    fireEvent.click(viewReportButtons[0]);

    await waitFor(() => {
      expect(api.getSession).toHaveBeenCalledWith("sess_hist_1");
      expect(screen.getByText("Performance & Evaluation Report")).toBeDefined();
    });
  });

  /* -------------------------------------------------------------------------
   * Scenario 8: Candidate-Safe Rendering & Zero Internal State Leakage
   * ------------------------------------------------------------------------- */
  it("Scenario 8: Verifies candidate UI contains no internal Planner, Critic, budget, or hidden states", async () => {
    const completedSession: SessionOut = {
      id: "sess_safety_800",
      role: "ai_pm",
      mode: "metrics",
      status: "completed",
      target_turns: 6,
      answered_count: 4,
      current_index: 4,
      model_name: "v2-engine",
      created_at: new Date().toISOString(),
      started_at: new Date().toISOString(),
      ended_at: new Date().toISOString(),
      depth: "complete",
      difficulty_label: "hard",
      modality: "voice",
      termination_reason: "target_duration_reached",
      revealed_findings: ["Checkout latency spiked by 350ms in EU-West region"],
      turns: [
        {
          id: "t_1",
          index: 0,
          turn_type: "main",
          question_text: "Our checkout conversion dropped 12%. How do you triage?",
          answer_text: "I would check latency logs by geographic region.",
          asked_at: new Date().toISOString(),
          answered_at: new Date().toISOString(),
        },
      ],
    };

    localStorage.setItem("aic_active_session_id", "sess_safety_800");
    vi.spyOn(api, "getSession").mockResolvedValue(completedSession);
    vi.spyOn(v2Api, "getEvaluation").mockResolvedValue(sampleSucceededEvaluation);

    renderApp();

    await waitFor(() => {
      expect(screen.getByText("Performance & Evaluation Report")).toBeDefined();
      expect(screen.getByText("Scheduled Duration Reached")).toBeDefined();
      expect(
        screen.getByText("Checkout latency spiked by 350ms in EU-West region")
      ).toBeDefined();
    });

    // Assert that NO internal orchestrator/evaluator variables leak to the DOM
    expect(screen.queryByText(/planner_decision/i)).toBeNull();
    expect(screen.queryByText(/budget_allocation/i)).toBeNull();
    expect(screen.queryByText(/difficulty_vector/i)).toBeNull();
    expect(screen.queryByText(/critic_reasoning/i)).toBeNull();
    expect(screen.queryByText(/hidden_root_cause_internal/i)).toBeNull();
    expect(screen.queryByText(/unverified_evidence/i)).toBeNull();
  });
});
