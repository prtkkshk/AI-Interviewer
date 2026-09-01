import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ReadinessPage } from "../pages/ReadinessPage";
import { v2Api } from "../api/client";
import type { InterviewConfig, ProfileResponse, V2SessionResponse } from "../types/api";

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

describe("Readiness Flow (ReadinessPage)", () => {
  const sampleConfig: InterviewConfig = {
    role: "pm",
    mode: "product_sense",
    depth: "medium",
    difficulty: "standard",
    modality: "voice",
  };

  const sampleProfile: ProfileResponse = {
    id: "prof_123",
    user_id: "u_1",
    version: 1,
    is_approved: true,
    structured_profile: {
      role_target: "Product Manager",
      resume_evidence: [],
      jd_emphasis: [],
      skills: [],
    },
  };

  const mockV2SessionResponse: V2SessionResponse = {
    id: "sess_v2_123",
    status: "created",
    role: "pm",
    mode: "product_sense",
    depth: "medium",
    difficulty_label: "standard",
    modality: "voice",
    target_duration_minutes: 35,
    current_turn_index: 0,
    total_turns_completed: 0,
    max_turns: 12,
    status_message: "Ready to begin",
    created_at: new Date().toISOString(),
    started_at: null,
    ended_at: null,
  };

  it("displays complete configuration summary", () => {
    renderWithQuery(
      <ReadinessPage
        config={sampleConfig}
        profile={sampleProfile}
        onSessionStarted={vi.fn()}
        onBackToConfig={vi.fn()}
      />
    );

    expect(screen.getByText("Product Manager")).toBeDefined();
    expect(screen.getByText("Product Sense")).toBeDefined();
    expect(screen.getByText("Medium (30–35 min)")).toBeDefined();
    expect(screen.getByText("standard")).toBeDefined();
    expect(screen.getByText("Approved Snapshot")).toBeDefined();
    expect(screen.getByText("Voice (Push-to-Talk)")).toBeDefined();
  });

  it("allows switching modality directly from readiness screen", () => {
    renderWithQuery(
      <ReadinessPage
        config={sampleConfig}
        profile={null}
        onSessionStarted={vi.fn()}
        onBackToConfig={vi.fn()}
      />
    );

    // Click Switch to Text Mode
    fireEvent.click(screen.getByText("Switch to Text Mode"));

    expect(screen.getByText("Text Mode Selected")).toBeDefined();
    expect(screen.getByText("Switch to Voice Mode")).toBeDefined();
  });

  it("creates session and transitions to interview on readiness confirmation", async () => {
    const onSessionStarted = vi.fn();
    vi.spyOn(v2Api, "createSession").mockResolvedValue(mockV2SessionResponse);

    renderWithQuery(
      <ReadinessPage
        config={sampleConfig}
        profile={sampleProfile}
        onSessionStarted={onSessionStarted}
        onBackToConfig={vi.fn()}
      />
    );

    const startButton = screen.getByText("I'm Ready — Begin Interview");
    fireEvent.click(startButton);

    await waitFor(() => {
      expect(v2Api.createSession).toHaveBeenCalledWith({
        role: "pm",
        mode: "product_sense",
        depth: "medium",
        starting_difficulty: "standard",
        modality: "voice",
        profile_id: "prof_123",
        jd_text: null,
      });
      expect(onSessionStarted).toHaveBeenCalledWith(
        expect.objectContaining({
          id: "sess_v2_123",
          status: "created",
          role: "pm",
          mode: "product_sense",
        })
      );
    });
  });
});
