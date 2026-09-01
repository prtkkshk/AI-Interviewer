import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { describe, expect, it, vi, beforeEach } from "vitest";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { DonePage } from "../pages/DonePage";
import { v2Api } from "../api/client";
import type { SessionOut, EvaluationReportResponse } from "../types/api";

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

describe("Post-Interview Report and Session UX (DonePage)", () => {
  const sampleCompletedSession: SessionOut = {
    id: "sess_completed_123",
    role: "pm",
    mode: "product_sense",
    status: "completed",
    target_turns: 6,
    answered_count: 6,
    current_index: 6,
    model_name: "v2-engine",
    created_at: new Date().toISOString(),
    started_at: new Date(Date.now() - 30 * 60000).toISOString(),
    ended_at: new Date().toISOString(),
    depth: "medium",
    difficulty_label: "standard",
    modality: "voice",
    target_duration_minutes: 30,
    status_message: "Interview complete",
    termination_reason: "evidence_sufficient",
    revealed_findings: [],
    turns: [
      {
        id: "turn_1",
        index: 0,
        turn_type: "main",
        question_text: "How would you design a grocery delivery service for seniors?",
        answer_text: "I would start by understanding the unique pain points of senior citizens, including accessibility, physical delivery assistance, and simple phone-friendly ordering.",
        asked_at: new Date().toISOString(),
        answered_at: new Date().toISOString(),
      },
      {
        id: "turn_2",
        index: 1,
        turn_type: "pushback",
        question_text: "Phone ordering has high labor costs. How do you make unit economics sustainable?",
        answer_text: "We can subsidize phone support by partnering with local community organizations and providing batch delivery routes during off-peak hours.",
        asked_at: new Date().toISOString(),
        answered_at: new Date().toISOString(),
      },
    ],
  };

  const sampleReportResponse: EvaluationReportResponse = {
    status: "succeeded",
    progress: 100,
    results: [
      {
        dimension: "User Empathy & Problem Definition",
        score: 5,
        confidence: "high",
        abstained: false,
        rationale: "Demonstrated clear understanding of senior citizen needs with concrete accessibility considerations.",
        evidence: [
          {
            quote: "understanding the unique pain points of senior citizens, including accessibility",
            turn_id: "turn_1",
            verified: true,
            match_ratio: 1.0,
          },
        ],
      },
      {
        dimension: "Economic Viability & Tradeoffs",
        score: 4,
        confidence: "high",
        abstained: false,
        rationale: "Proposed creative solutions to phone support costs using batching and community partnerships.",
        evidence: [
          {
            quote: "subsidize phone support by partnering with local community organizations",
            turn_id: "turn_2",
            verified: true,
            match_ratio: 1.0,
          },
        ],
      },
      {
        dimension: "Metrics & Success Measurement",
        score: 2,
        confidence: "medium",
        abstained: false,
        rationale: "Did not define quantitative North Star metrics or conversion tracking targets.",
        evidence: [],
      },
      {
        dimension: "Technical Architecture",
        score: null,
        confidence: "low",
        abstained: true,
        rationale: "Technical infrastructure details were not covered during this product interview.",
        evidence: [],
      },
    ],
    guardrails: [
      {
        type: "contradiction",
        severity: "info",
        message: "Your answer didn't fully back up the resume claim 'Scaled grocery app to 100k users'.",
        advice: "Have the specifics ready on how you measured conversion and retention.",
      },
    ],
  };

  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("renders evaluation report with composite score, strengths, and weaknesses from valid evaluation data", async () => {
    vi.spyOn(v2Api, "getEvaluation").mockResolvedValue(sampleReportResponse);

    renderWithQuery(
      <DonePage session={sampleCompletedSession} onRestart={vi.fn()} />
    );

    // Header & Meta
    expect(screen.getByText("Performance & Evaluation Report")).toBeDefined();
    expect(screen.getAllByText(/Product Manager/).length).toBeGreaterThan(0);
    expect(screen.getByText(/Full Assessment/)).toBeDefined();

    // Wait for evaluation to load and render
    await waitFor(() => {
      expect(screen.getByText("Overall Performance")).toBeDefined();
      expect(screen.getByText("3.7")).toBeDefined(); // (5 + 4 + 2) / 3 = 3.666 -> 3.7
      expect(screen.getByText("Strong Performance")).toBeDefined();
    });

    // Strengths section
    expect(screen.getByText("Key Strengths")).toBeDefined();
    expect(screen.getAllByText("User Empathy & Problem Definition").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Score: 5/5").length).toBeGreaterThan(0);

    // Weaknesses / Growth areas section
    expect(screen.getByText("Areas for Growth")).toBeDefined();
    expect(screen.getAllByText("Metrics & Success Measurement").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Score: 2/5").length).toBeGreaterThan(0);
  });

  it("renders verified evidence quotes and abstention states cleanly with zero invented quotes", async () => {
    vi.spyOn(v2Api, "getEvaluation").mockResolvedValue(sampleReportResponse);

    renderWithQuery(
      <DonePage session={sampleCompletedSession} onRestart={vi.fn()} />
    );

    await waitFor(() => {
      expect(screen.getByText("Detailed Competency Breakdown")).toBeDefined();
    });

    // Verified quote should be present
    expect(
      screen.getAllByText(
        /"understanding the unique pain points of senior citizens, including accessibility"/
      ).length
    ).toBeGreaterThan(0);

    // Abstained dimension should be displayed as Abstained with low confidence note
    expect(screen.getAllByText("Technical Architecture").length).toBeGreaterThan(0);
    const abstainedBadges = screen.getAllByText("Abstained");
    expect(abstainedBadges.length).toBeGreaterThan(0);

    // Missing evidence message for dimension with no quotes
    const missingEvidenceNotes = screen.getAllByText(
      "No verified quotes extracted from transcript for this dimension."
    );
    expect(missingEvidenceNotes.length).toBeGreaterThan(0);
  });

  it("renders termination reason context appropriately", async () => {
    vi.spyOn(v2Api, "getEvaluation").mockResolvedValue(sampleReportResponse);

    const candidateEndedSession: SessionOut = {
      ...sampleCompletedSession,
      termination_reason: "candidate_end",
    };

    renderWithQuery(
      <DonePage session={candidateEndedSession} onRestart={vi.fn()} />
    );

    expect(screen.getByText("Interview Concluded Early")).toBeDefined();
    expect(
      screen.getByText(
        "You chose to end the interview early. Your completed responses were recorded and evaluated against the standard rubric."
      )
    ).toBeDefined();
    expect(screen.getByText("Concluded Early")).toBeDefined();
  });

  it("renders evaluation loading/progress state while evaluation is queued or running", async () => {
    vi.spyOn(v2Api, "getEvaluation").mockResolvedValue({
      status: "running",
      progress: 45,
      results: [],
      guardrails: [],
    });

    renderWithQuery(
      <DonePage session={sampleCompletedSession} onRestart={vi.fn()} />
    );

    await waitFor(() => {
      expect(
        screen.getByText(/The evaluator is analyzing your interview... \(45%\)/)
      ).toBeDefined();
    });
  });

  it("renders evaluation failure state with retry option", async () => {
    vi.spyOn(v2Api, "getEvaluation").mockResolvedValue({
      status: "failed",
      progress: 0,
      results: [],
      guardrails: [],
    });

    renderWithQuery(
      <DonePage session={sampleCompletedSession} onRestart={vi.fn()} />
    );

    await waitFor(() => {
      expect(screen.getByText("Evaluation Failed")).toBeDefined();
      expect(screen.getByText("Retry Evaluation")).toBeDefined();
    });
  });

  it("provides full transcript access and copy functionality", async () => {
    vi.spyOn(v2Api, "getEvaluation").mockResolvedValue(sampleReportResponse);

    renderWithQuery(
      <DonePage session={sampleCompletedSession} onRestart={vi.fn()} />
    );

    expect(screen.getByText("Full Interview Transcript")).toBeDefined();
    expect(
      screen.getByText("How would you design a grocery delivery service for seniors?")
    ).toBeDefined();
    expect(screen.getByText("Copy Transcript")).toBeDefined();
  });

  it("handles start another interview navigation cleanly", async () => {
    vi.spyOn(v2Api, "getEvaluation").mockResolvedValue(sampleReportResponse);
    const onRestart = vi.fn();

    renderWithQuery(
      <DonePage session={sampleCompletedSession} onRestart={onRestart} />
    );

    const restartButton = screen.getByText("Start Another Interview");
    fireEvent.click(restartButton);

    expect(onRestart).toHaveBeenCalledTimes(1);
  });

  it("renders candidate-safe output with zero leaks of internal orchestration state", async () => {
    vi.spyOn(v2Api, "getEvaluation").mockResolvedValue(sampleReportResponse);

    renderWithQuery(
      <DonePage session={sampleCompletedSession} onRestart={vi.fn()} />
    );

    await waitFor(() => {
      expect(screen.getByText("Performance & Evaluation Report")).toBeDefined();
    });

    // Zero internal engine or evaluator leakages
    expect(screen.queryByText(/planner_decision/i)).toBeNull();
    expect(screen.queryByText(/turn_analysis/i)).toBeNull();
    expect(screen.queryByText(/difficulty_vector/i)).toBeNull();
    expect(screen.queryByText(/budget_state/i)).toBeNull();
    expect(screen.queryByText(/hidden_root_cause/i)).toBeNull();
    expect(screen.queryByText(/evaluator_batched\.md/i)).toBeNull();
  });
});
