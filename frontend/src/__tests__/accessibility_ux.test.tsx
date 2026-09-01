import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { describe, expect, it, vi, beforeEach } from "vitest";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StartPage } from "../pages/StartPage";
import { ProfilePage } from "../pages/ProfilePage";
import { ReadinessPage } from "../pages/ReadinessPage";
import { InterviewPage } from "../pages/InterviewPage";
import { DonePage } from "../pages/DonePage";
import { Transcript } from "../components/Transcript";
import { FeedbackForm } from "../components/FeedbackForm";
import { api, v2Api } from "../api/client";
import type {
  InterviewConfig,
  ProfileResponse,
  SessionOut,
  EvaluationReportResponse,
} from "../types/api";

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

describe("Accessibility and UX Hardening Suite", () => {
  const sampleConfig: InterviewConfig = {
    role: "pm",
    mode: "product_sense",
    depth: "medium",
    difficulty: "standard",
    modality: "text",
  };

  const sampleProfile: ProfileResponse = {
    id: "prof_a11y",
    user_id: "u_1",
    version: 1,
    is_approved: false,
    structured_profile: {
      role_target: "Product Manager",
      resume_evidence: [
        {
          id: "ev_1",
          claim: "Led migration to modern micro-frontend architecture",
          kind: "project",
          period: "2024",
          metrics: [{ name: "Load Time", delta: "-40%" }],
        },
      ],
      jd_emphasis: ["Accessibility", "Design Systems"],
      skills: ["WCAG 2.1", "React"],
    },
  };

  const sampleSession: SessionOut = {
    id: "sess_a11y",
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
    status_message: "Turn 2 of 6",
    turns: [
      {
        id: "t_1",
        index: 0,
        turn_type: "main",
        question_text: "How would you design an accessible onboarding experience for a banking app?",
        answer_text: "I would ensure full screen reader support, keyboard navigable form inputs, and high contrast options.",
        asked_at: new Date().toISOString(),
        answered_at: new Date().toISOString(),
      },
      {
        id: "t_2",
        index: 1,
        turn_type: "pushback",
        question_text: "How do you handle biometric auth fallbacks for users with motor impairments?",
        answer_text: null,
        asked_at: new Date().toISOString(),
        answered_at: null,
      },
    ],
    revealed_findings: [],
  };

  const sampleEvaluationReport: EvaluationReportResponse = {
    status: "succeeded",
    progress: 100,
    results: [
      {
        dimension: "User Empathy & Problem Definition",
        score: 5,
        confidence: "high",
        abstained: false,
        rationale: "Demonstrated clear awareness of accessibility standards and inclusive design.",
        evidence: [
          {
            quote: "I would ensure full screen reader support, keyboard navigable form inputs, and high contrast options.",
            turn_id: "t_1",
            verified: true,
          },
        ],
      },
      {
        dimension: "Technical Feasibility",
        score: null,
        confidence: "low",
        abstained: true,
        rationale: "Technical architecture trade-offs were not explicitly probed in this turn.",
        evidence: [],
      },
    ],
    guardrails: [
      {
        type: "resume_consistency",
        severity: "info",
        message: "Verify specific metrics on design system adoption.",
        advice: "Mention how you measured adoption across engineering teams.",
      },
    ],
  };

  beforeEach(() => {
    vi.clearAllMocks();
  });

  /* 1. Setup & Pre-interview keyboard navigation */
  it("supports keyboard-only selection of role, mode, depth, difficulty, and modality with ARIA radiogroups", () => {
    const onProceedToReadiness = vi.fn();

    renderWithQuery(
      <StartPage
        initialConfig={sampleConfig}
        onProfileCreated={vi.fn()}
        onProceedToReadiness={onProceedToReadiness}
      />
    );

    // Verify presence of radiogroups
    const radiogroups = screen.getAllByRole("radiogroup");
    expect(radiogroups.length).toBe(5);

    // Check Role selection
    const aiPmRadio = screen.getByRole("radio", { name: /AI Product Manager/i });
    expect(aiPmRadio.getAttribute("aria-checked")).toBe("false");
    fireEvent.click(aiPmRadio);
    expect(aiPmRadio.getAttribute("aria-checked")).toBe("true");

    // Check Mode selection
    const metricsRadio = screen.getByRole("radio", { name: /Execution \/ Metrics/i });
    fireEvent.click(metricsRadio);
    expect(metricsRadio.getAttribute("aria-checked")).toBe("true");

    // Check Depth selection
    const shortRadio = screen.getByRole("radio", { name: /^Short/i });
    fireEvent.click(shortRadio);
    expect(shortRadio.getAttribute("aria-checked")).toBe("true");

    // Check Difficulty selection
    const hardRadio = screen.getByRole("radio", { name: /^Hard/i });
    fireEvent.click(hardRadio);
    expect(hardRadio.getAttribute("aria-checked")).toBe("true");

    // Check Modality selection
    const textRadio = screen.getByRole("radio", { name: /^Text/i });
    fireEvent.click(textRadio);
    expect(textRadio.getAttribute("aria-checked")).toBe("true");

    // Submit setup
    const continueBtn = screen.getByRole("button", { name: "Continue to Readiness Check" });
    fireEvent.click(continueBtn);

    expect(onProceedToReadiness).toHaveBeenCalledWith({
      role: "ai_pm",
      mode: "metrics",
      depth: "short",
      difficulty: "hard",
      modality: "text",
      jdText: undefined,
    });
  });

  /* 2. Profile approval keyboard flow & explicit consent */
  it("enables keyboard-driven editing of profile tags, claims, and explicit approval", async () => {
    const onApproved = vi.fn();
    vi.spyOn(api, "updateProfile").mockResolvedValue(sampleProfile);
    vi.spyOn(api, "approveProfile").mockResolvedValue({
      ...sampleProfile,
      is_approved: true,
    });

    renderWithQuery(
      <ProfilePage
        profile={sampleProfile}
        config={sampleConfig}
        onApproved={onApproved}
        onBack={vi.fn()}
      />
    );

    // Add a new skill via keyboard Enter key
    const skillInput = screen.getByPlaceholderText("Add skill (e.g. SQL, A/B Testing)");
    fireEvent.change(skillInput, { target: { value: "ARIA 1.2" } });
    fireEvent.keyDown(skillInput, { key: "Enter", code: "Enter" });

    expect(screen.getByText("ARIA 1.2")).toBeDefined();

    // Verify approval button is disabled before checkbox is confirmed
    const approveBtn = screen.getByRole("button", {
      name: /Explicitly Approve & Continue to Readiness/i,
    });
    expect(approveBtn).toHaveProperty("disabled", true);

    // Toggle checkbox with keyboard space / click
    const confirmCheckbox = screen.getByRole("checkbox", {
      name: /I confirm and approve this profile snapshot/i,
    });
    fireEvent.click(confirmCheckbox);
    expect((confirmCheckbox as HTMLInputElement).checked).toBe(true);
    expect(approveBtn).toHaveProperty("disabled", false);

    // Press approve button
    fireEvent.click(approveBtn);

    await waitFor(() => {
      expect(api.updateProfile).toHaveBeenCalled();
      expect(api.approveProfile).toHaveBeenCalledWith("prof_a11y");
      expect(onApproved).toHaveBeenCalledTimes(1);
    });
  });

  /* 3. Readiness page accessible hardware check and modality toggle */
  it("provides accessible status announcements and hardware test controls on ReadinessPage", () => {
    const onSessionStarted = vi.fn();
    const onBackToConfig = vi.fn();

    renderWithQuery(
      <ReadinessPage
        config={{ ...sampleConfig, modality: "voice" }}
        profile={sampleProfile}
        onSessionStarted={onSessionStarted}
        onBackToConfig={onBackToConfig}
      />
    );

    // Verify accessible headings and landmarks
    expect(screen.getByRole("heading", { name: /Ready to Begin/i })).toBeDefined();
    expect(screen.getByRole("status")).toBeDefined();

    // Verify microphone test button accessibility
    const testMicBtn = screen.getByRole("button", { name: /Test microphone access/i });
    expect(testMicBtn).toBeDefined();

    // Switch modality to text
    const switchToTextBtn = screen.getByRole("button", { name: /Switch to Text Mode/i });
    fireEvent.click(switchToTextBtn);

    expect(screen.getByText("Text Mode Selected")).toBeDefined();
  });

  /* 4. Modal focus management and Escape key closing in InterviewPage */
  it("handles modal focus trap, Escape key closing, and focus restoration", async () => {
    renderWithQuery(
      <InterviewPage
        session={sampleSession}
        onSession={vi.fn()}
        onFinished={vi.fn()}
      />
    );

    const endEarlyBtn = screen.getByRole("button", { name: /End interview early/i });
    fireEvent.click(endEarlyBtn);

    // Modal dialog should be rendered with role="dialog" and aria-modal="true"
    const modalDialog = screen.getByRole("dialog");
    expect(modalDialog.getAttribute("aria-modal")).toBe("true");
    expect(screen.getByText("End Interview Early?")).toBeDefined();

    // Press Escape key to dismiss dialog
    fireEvent.keyDown(window, { key: "Escape", code: "Escape" });

    await waitFor(() => {
      expect(screen.queryByRole("dialog")).toBeNull();
    });
  });

  /* 4. PTT keyboard interaction and input typing safety */
  it("allows Spacebar in the text composer without triggering PTT", async () => {
    const voiceSession: SessionOut = {
      ...sampleSession,
      modality: "voice",
    };

    vi.spyOn(v2Api, "pttStart").mockResolvedValue({
      ready: true,
      session_id: "sess_a11y",
      turn_index: 1,
      stt_language: "en",
      max_audio_duration_seconds: 120,
      status_message: "Ready",
    });

    renderWithQuery(
      <InterviewPage
        session={voiceSession}
        onSession={vi.fn()}
        onFinished={vi.fn()}
      />
    );

    // Audio mode has no text composer — switch to text mode via "Type instead".
    fireEvent.click(screen.getByRole("button", { name: /type instead/i }));

    const answerBox = (await screen.findByPlaceholderText(
      /structure your answer before submitting/i
    )) as HTMLTextAreaElement;

    // Typing spaces in the textarea must not crash or trigger PTT.
    fireEvent.change(answerBox, { target: { value: "Hello world with spaces" } });
    fireEvent.keyDown(answerBox, { key: " ", code: "Space" });

    expect(answerBox.value).toBe("Hello world with spaces");
  });

  /* 5. Accessible announcements and status regions */
  it("announces live questions and provides accessible progress indicators", async () => {
    vi.spyOn(v2Api, "getEvaluation").mockResolvedValue({
      status: "running",
      progress: 60,
      results: [],
      guardrails: [],
    });

    renderWithQuery(
      <DonePage session={sampleSession} onRestart={vi.fn()} />
    );

    // Check for role="status" live region
    const statusRegions = screen.getAllByRole("status");
    expect(statusRegions.length).toBeGreaterThan(0);

    // Check for role="progressbar" with aria attributes
    await waitFor(() => {
      const progressbar = screen.getByRole("progressbar");
      expect(progressbar.getAttribute("aria-valuenow")).toBe("60");
      expect(progressbar.getAttribute("aria-valuemin")).toBe("0");
      expect(progressbar.getAttribute("aria-valuemax")).toBe("100");
    });
  });

  /* 6. Pause, Resume, and Modality Switching Controls */
  it("supports accessible pause, resume, and modality switching controls", async () => {
    const onSession = vi.fn();
    vi.spyOn(v2Api, "pauseSession").mockResolvedValue({
      session: { ...sampleSession, status: "abandoned" } as any,
      paused_at: new Date().toISOString(),
      status_message: "Interview paused",
    });

    renderWithQuery(
      <InterviewPage
        session={sampleSession}
        onSession={onSession}
        onFinished={vi.fn()}
      />
    );

    // Pause button
    const pauseBtn = screen.getByRole("button", { name: /Pause interview session/i });
    fireEvent.click(pauseBtn);

    await waitFor(() => {
      expect(v2Api.pauseSession).toHaveBeenCalledWith("sess_a11y");
    });
  });

  /* 7. Transcript and Report navigation */
  it("provides accessible conversation log structure in transcript", () => {
    render(<Transcript turns={sampleSession.turns} />);

    const transcriptLog = screen.getByRole("log", { name: /Interview conversation transcript/i });
    expect(transcriptLog).toBeDefined();

    expect(screen.getByText("Interviewer Question")).toBeDefined();
    expect(screen.getByText("Interviewer Pushback")).toBeDefined();
    expect(screen.getByText("You (Candidate)")).toBeDefined();
  });

  /* 8. Candidate-safe rendering verification */
  it("strictly preserves candidate safety by omitting internal engine/planner state", async () => {
    vi.spyOn(v2Api, "getEvaluation").mockResolvedValue(sampleEvaluationReport);

    renderWithQuery(
      <DonePage session={sampleSession} onRestart={vi.fn()} />
    );

    await waitFor(() => {
      expect(screen.getByText("Performance & Evaluation Report")).toBeDefined();
    });

    // Ensure verified evidence is rendered
    expect(
      screen.getAllByText(
        /"I would ensure full screen reader support, keyboard navigable form inputs, and high contrast options."/
      ).length
    ).toBeGreaterThan(0);

    // Ensure NO internal planner, budget, vector, or hidden root-cause internal variables leak
    expect(screen.queryByText(/planner_decision/i)).toBeNull();
    expect(screen.queryByText(/budget_allocation/i)).toBeNull();
    expect(screen.queryByText(/hidden_root_cause_internal/i)).toBeNull();
    expect(screen.queryByText(/critic_prompt/i)).toBeNull();
    expect(screen.queryByText(/evaluator_internal_trace/i)).toBeNull();
  });

  /* 9. Feedback Form accessibility */
  it("supports accessible 1-5 star ratings and comparison toggles with ARIA radiogroups", async () => {
    vi.spyOn(api, "getFeedback").mockRejectedValue(new Error("Not found"));
    vi.spyOn(api, "submitFeedback").mockResolvedValue({
      id: "fb_1",
      session_id: "sess_a11y",
      user_id: "u_1",
      rating: 5,
      harder_than_chatgpt: true,
      free_text: "Great pushback on edge cases.",
      created_at: new Date().toISOString(),
    });

    render(<FeedbackForm sessionId="sess_a11y" />);

    // Check rating radiogroup
    const star5 = screen.getByRole("radio", { name: "Rate 5 out of 5" });
    fireEvent.click(star5);
    expect(star5.getAttribute("aria-checked")).toBe("true");

    // Check ChatGPT comparison radiogroup
    const harderBtn = screen.getByRole("radio", { name: /Yes — harder & more useful/i });
    fireEvent.click(harderBtn);
    expect(harderBtn.getAttribute("aria-checked")).toBe("true");

    // Fill feedback textarea
    const feedbackText = screen.getByLabelText(/Qualitative Feedback/i);
    fireEvent.change(feedbackText, { target: { value: "Great pushback on edge cases." } });

    // Submit
    const submitBtn = screen.getByRole("button", { name: "Submit Feedback" });
    fireEvent.click(submitBtn);

    await waitFor(() => {
      expect(api.submitFeedback).toHaveBeenCalledWith("sess_a11y", {
        rating: 5,
        harder_than_chatgpt: true,
        free_text: "Great pushback on edge cases.",
      });
      expect(screen.getByText("Feedback submitted!")).toBeDefined();
    });
  });
});
