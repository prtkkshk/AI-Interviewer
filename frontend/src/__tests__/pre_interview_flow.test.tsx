import { render, screen, fireEvent } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StartPage } from "../pages/StartPage";

function renderWithQuery(ui: React.ReactElement) {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
    },
  });
  return render(
    <QueryClientProvider client={queryClient}>{ui}</QueryClientProvider>
  );
}

describe("Pre-Interview Configuration Flow (StartPage)", () => {
  it("renders role, mode, depth, difficulty, and modality options", () => {
    const onProfileCreated = vi.fn();
    const onProceedToReadiness = vi.fn();

    renderWithQuery(
      <StartPage
        onProfileCreated={onProfileCreated}
        onProceedToReadiness={onProceedToReadiness}
      />
    );

    // Roles
    expect(screen.getByText("Product Manager")).toBeDefined();
    expect(screen.getByText("AI Product Manager")).toBeDefined();

    // Modes
    expect(screen.getByText("Product Sense")).toBeDefined();
    expect(screen.getByText("Execution / Metrics")).toBeDefined();
    expect(screen.getByText("Behavioral")).toBeDefined();

    // Depths
    expect(screen.getByText("Short")).toBeDefined();
    expect(screen.getByText("Medium")).toBeDefined();
    expect(screen.getByText("Complete")).toBeDefined();

    // Difficulties
    expect(screen.getByText("Beginner")).toBeDefined();
    expect(screen.getByText("Hard")).toBeDefined();
    expect(screen.getByText("Expert")).toBeDefined();

    // Modalities
    expect(screen.getByText("Voice (Push-to-Talk)")).toBeDefined();
    expect(screen.getByText("Text")).toBeDefined();

    // Standard appears in both Mode and Difficulty
    const standardElements = screen.getAllByText("Standard");
    expect(standardElements.length).toBe(2);
  });

  it("allows selecting AI PM role, Product Sense mode, Short depth, Hard difficulty, and Text modality", () => {
    const onProceedToReadiness = vi.fn();

    renderWithQuery(
      <StartPage
        onProfileCreated={vi.fn()}
        onProceedToReadiness={onProceedToReadiness}
      />
    );

    // Select AI PM
    fireEvent.click(screen.getByText("AI Product Manager"));

    // Select Product Sense
    fireEvent.click(screen.getByText("Product Sense"));

    // Select Short Depth
    fireEvent.click(screen.getByText("Short"));

    // Select Hard Difficulty
    fireEvent.click(screen.getByText("Hard"));

    // Select Text Modality
    fireEvent.click(screen.getByText("Text"));

    // Click Continue
    fireEvent.click(screen.getByText("Continue to Readiness Check"));

    expect(onProceedToReadiness).toHaveBeenCalledTimes(1);
    expect(onProceedToReadiness).toHaveBeenCalledWith({
      role: "ai_pm",
      mode: "product_sense",
      depth: "short",
      difficulty: "hard",
      modality: "text",
      jdText: undefined,
    });
  });

  it("handles optional resume and JD entry", () => {
    renderWithQuery(
      <StartPage
        onProfileCreated={vi.fn()}
        onProceedToReadiness={vi.fn()}
      />
    );

    // Click to expand resume/JD
    fireEvent.click(screen.getByText("+ Add Resume / JD"));

    const resumeInput = screen.getByPlaceholderText("Paste your resume experience and project claims...");
    const jdInput = screen.getByPlaceholderText("Paste the job description or role requirements...");

    fireEvent.change(resumeInput, { target: { value: "Led growth team to increase activation by 15%." } });
    fireEvent.change(jdInput, { target: { value: "Looking for an APM with experimentation experience." } });

    expect(screen.getByText("Extract & Review Profile")).toBeDefined();
  });
});
