import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ProfilePage } from "../pages/ProfilePage";
import { api } from "../api/client";
import type { InterviewConfig, ProfileResponse } from "../types/api";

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

describe("Profile Review & Explicit Approval Flow (ProfilePage)", () => {
  const sampleProfile: ProfileResponse = {
    id: "prof_123",
    user_id: "u_1",
    version: 1,
    is_approved: false,
    structured_profile: {
      role_target: "Associate Product Manager",
      resume_evidence: [
        {
          id: "ev_1",
          claim: "Built onboarding experiment that grew retention",
          kind: "internship",
          period: "Summer 2024",
          metrics: [{ name: "Retention", delta: "+12%" }],
        },
      ],
      jd_emphasis: ["A/B Testing", "Growth"],
      skills: ["Product Strategy", "SQL"],
    },
  };

  const sampleConfig: InterviewConfig = {
    role: "pm",
    mode: "standard",
    depth: "medium",
    difficulty: "standard",
    modality: "voice",
  };

  it("renders structured profile fields accurately", () => {
    renderWithQuery(
      <ProfilePage
        profile={sampleProfile}
        config={sampleConfig}
        onApproved={vi.fn()}
        onBack={vi.fn()}
      />
    );

    expect(screen.getByDisplayValue("Associate Product Manager")).toBeDefined();
    expect(screen.getByDisplayValue("Built onboarding experiment that grew retention")).toBeDefined();
    expect(screen.getByDisplayValue("internship")).toBeDefined();
    expect(screen.getByDisplayValue("Summer 2024")).toBeDefined();
    expect(screen.getByText("Retention")).toBeDefined();
    expect(screen.getByText("(+12%)")).toBeDefined();
    expect(screen.getByText("A/B Testing")).toBeDefined();
    expect(screen.getByText("Growth")).toBeDefined();
    expect(screen.getByText("Product Strategy")).toBeDefined();
    expect(screen.getByText("SQL")).toBeDefined();
  });

  it("enforces explicit confirmation checkbox before approval button is enabled", async () => {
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

    const approveButton = screen.getByText("Explicitly Approve & Continue to Readiness");
    // Initially disabled because confirmation checkbox is unchecked
    expect(approveButton).toHaveProperty("disabled", true);

    // Check confirmation checkbox
    const confirmCheckbox = screen.getByRole("checkbox");
    fireEvent.click(confirmCheckbox);

    // Now button should be enabled
    expect(approveButton).toHaveProperty("disabled", false);

    // Click approve
    fireEvent.click(approveButton);

    await waitFor(() => {
      expect(api.updateProfile).toHaveBeenCalledWith("prof_123", expect.anything());
      expect(api.approveProfile).toHaveBeenCalledWith("prof_123");
      expect(onApproved).toHaveBeenCalledTimes(1);
    });
  });

  it("allows editing evidence claims and saving drafts", async () => {
    vi.spyOn(api, "updateProfile").mockResolvedValue(sampleProfile);

    renderWithQuery(
      <ProfilePage
        profile={sampleProfile}
        config={sampleConfig}
        onApproved={vi.fn()}
        onBack={vi.fn()}
      />
    );

    const claimInput = screen.getByDisplayValue("Built onboarding experiment that grew retention");
    fireEvent.change(claimInput, {
      target: { value: "Built viral loop that boosted organic signups by 25%" },
    });

    const saveDraftButton = screen.getByText("Save Draft");
    fireEvent.click(saveDraftButton);

    await waitFor(() => {
      expect(api.updateProfile).toHaveBeenCalledWith(
        "prof_123",
        expect.objectContaining({
          resume_evidence: expect.arrayContaining([
            expect.objectContaining({
              claim: "Built viral loop that boosted organic signups by 25%",
            }),
          ]),
        })
      );
    });
  });
});
