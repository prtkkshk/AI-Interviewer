import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import type {
  InterviewConfig,
  InterviewDepth,
  InterviewDifficulty,
  InterviewModality,
  Mode,
  ProfileResponse,
  Role,
} from "../types/api";

const MODES: { value: Mode; label: string; pressure: string }[] = [
  {
    value: "standard",
    label: "Standard",
    pressure: "Sequential questions with structured follow-ups on vague points.",
  },
  {
    value: "product_sense",
    label: "Product Sense",
    pressure: "The interviewer challenges assumptions and introduces mid-answer constraints.",
  },
  {
    value: "metrics",
    label: "Execution / Metrics",
    pressure: "Investigate a metrics drop with hidden root cause data to uncover.",
  },
  {
    value: "behavioral",
    label: "Behavioral",
    pressure: "STAR-structured probing for outcomes, conflicts, and specific ownership.",
  },
];

const DEPTHS: { value: InterviewDepth; label: string; targetTime: string; maxTime: string; desc: string }[] = [
  {
    value: "short",
    label: "Short",
    targetTime: "~20 min",
    maxTime: "25 min max",
    desc: "Rapid practice focused on core competency evaluation.",
  },
  {
    value: "medium",
    label: "Medium",
    targetTime: "30–35 min",
    maxTime: "40 min max",
    desc: "Standard interview loop with thorough follow-ups.",
  },
  {
    value: "complete",
    label: "Complete",
    targetTime: "~60 min",
    maxTime: "65 min max",
    desc: "Deep multi-stage interview simulating a full on-site round.",
  },
];

const DIFFICULTIES: { value: InterviewDifficulty; label: string; desc: string }[] = [
  {
    value: "beginner",
    label: "Beginner",
    desc: "Foundational frameworks, patient follow-ups, guided probing.",
  },
  {
    value: "standard",
    label: "Standard",
    desc: "Calibrated fresher/APM bar with realistic pressure and pushback.",
  },
  {
    value: "hard",
    label: "Hard",
    desc: "Aggressive pushback, strict tradeoff demands, and edge-case probing.",
  },
  {
    value: "expert",
    label: "Expert",
    desc: "Ambiguous constraints, deep technical/strategic probing, high bar.",
  },
];

const MODALITIES: { value: InterviewModality; label: string; badge: string; desc: string }[] = [
  {
    value: "voice",
    label: "Voice (Push-to-Talk)",
    badge: "Primary Experience",
    desc: "Realistic conversational mock interview with speech recognition and audio responses.",
  },
  {
    value: "text",
    label: "Text",
    badge: "Alternative / Fallback",
    desc: "Type structured answers with keyboard shortcuts and markdown formatting.",
  },
];

export function StartPage({
  initialConfig,
  onProfileCreated,
  onProceedToReadiness,
}: {
  initialConfig?: Partial<InterviewConfig>;
  onProfileCreated: (profile: ProfileResponse, config: InterviewConfig) => void;
  onProceedToReadiness: (config: InterviewConfig) => void;
}) {
  const [role, setRole] = useState<Role>(initialConfig?.role || "pm");
  const [mode, setMode] = useState<Mode>(initialConfig?.mode || "standard");
  const [depth, setDepth] = useState<InterviewDepth>(initialConfig?.depth || "medium");
  const [difficulty, setDifficulty] = useState<InterviewDifficulty>(
    initialConfig?.difficulty || "standard"
  );
  const [modality, setModality] = useState<InterviewModality>(
    initialConfig?.modality || "voice"
  );

  const [resumeText, setResumeText] = useState("");
  const [jdText, setJdText] = useState("");
  const [showProfileInput, setShowProfileInput] = useState(false);

  const health = useQuery({ queryKey: ["llm-health"], queryFn: api.llmHealth });

  const hasProfileInput = resumeText.trim().length > 0 || jdText.trim().length > 0;

  const currentConfig: InterviewConfig = {
    role,
    mode,
    depth,
    difficulty,
    modality,
    jdText: jdText.trim() || undefined,
  };

  const extractProfileMutation = useMutation({
    mutationFn: () => api.createProfile(resumeText, jdText),
    onSuccess: (data) => onProfileCreated(data, currentConfig),
  });

  const handleContinue = () => {
    if (hasProfileInput) {
      extractProfileMutation.mutate();
    } else {
      onProceedToReadiness(currentConfig);
    }
  };

  return (
    <div className="mx-auto max-w-3xl space-y-8 p-6 md:p-8">
      <header>
        <h1 className="text-3xl font-semibold tracking-tight text-slate-900">
          Interview Setup
        </h1>
        <p className="mt-2 text-slate-600">
          Configure your mock interview session. The interview adapts dynamically to your
          answers with evidence-backed evaluation.
        </p>
      </header>

      {health.data && !health.data.ok && (
        <div role="alert" className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900">
          <p className="font-medium">LLM service check</p>
          <p className="mt-1">{health.data.hint ?? health.data.error}</p>
        </div>
      )}

      {/* Role Selection */}
      <section className="space-y-3" aria-labelledby="role-heading">
        <h2 id="role-heading" className="text-sm font-semibold uppercase tracking-wide text-slate-500">
          1. Target Role
        </h2>
        <div role="radiogroup" aria-labelledby="role-heading" className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {(["pm", "ai_pm"] as Role[]).map((value) => (
            <button
              key={value}
              type="button"
              role="radio"
              aria-checked={role === value}
              onClick={() => setRole(value)}
              className={`rounded-lg border p-4 text-left transition min-h-[52px] focus-visible:ring-2 focus-visible:ring-indigo-600 focus-visible:ring-offset-2 ${
                role === value
                  ? "border-indigo-600 bg-indigo-50/70 ring-1 ring-indigo-600"
                  : "border-slate-200 bg-white hover:border-slate-300"
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-semibold text-slate-900">
                  {value === "pm" ? "Product Manager" : "AI Product Manager"}
                </span>
                {role === value && (
                  <span className="text-xs font-semibold text-indigo-600" aria-hidden="true">Selected</span>
                )}
              </div>
              <p className="mt-1 text-sm text-slate-500">
                {value === "pm"
                  ? "Core PM competencies: execution, metrics, strategy, and leadership."
                  : "AI/ML PM competencies: eval design, model tradeoffs, latency, and data."}
              </p>
            </button>
          ))}
        </div>
      </section>

      {/* Mode Selection */}
      <section className="space-y-3" aria-labelledby="mode-heading">
        <h2 id="mode-heading" className="text-sm font-semibold uppercase tracking-wide text-slate-500">
          2. Interview Mode
        </h2>
        <div role="radiogroup" aria-labelledby="mode-heading" className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {MODES.map((option) => (
            <button
              key={option.value}
              type="button"
              role="radio"
              aria-checked={mode === option.value}
              onClick={() => setMode(option.value)}
              className={`rounded-lg border p-4 text-left transition min-h-[52px] focus-visible:ring-2 focus-visible:ring-indigo-600 focus-visible:ring-offset-2 ${
                mode === option.value
                  ? "border-indigo-600 bg-indigo-50/70 ring-1 ring-indigo-600"
                  : "border-slate-200 bg-white hover:border-slate-300"
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-semibold text-slate-900">{option.label}</span>
                {mode === option.value && (
                  <span className="text-xs font-semibold text-indigo-600" aria-hidden="true">Selected</span>
                )}
              </div>
              <p className="mt-1 text-sm text-slate-500">{option.pressure}</p>
            </button>
          ))}
        </div>
      </section>

      {/* Depth Selection */}
      <section className="space-y-3" aria-labelledby="depth-heading">
        <div className="flex items-baseline justify-between">
          <h2 id="depth-heading" className="text-sm font-semibold uppercase tracking-wide text-slate-500">
            3. Interview Depth
          </h2>
          <span className="text-xs text-slate-400">Duration-guided adaptive pacing</span>
        </div>
        <div role="radiogroup" aria-labelledby="depth-heading" className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {DEPTHS.map((opt) => (
            <button
              key={opt.value}
              type="button"
              role="radio"
              aria-checked={depth === opt.value}
              onClick={() => setDepth(opt.value)}
              className={`rounded-lg border p-4 text-left transition min-h-[52px] focus-visible:ring-2 focus-visible:ring-indigo-600 focus-visible:ring-offset-2 ${
                depth === opt.value
                  ? "border-indigo-600 bg-indigo-50/70 ring-1 ring-indigo-600"
                  : "border-slate-200 bg-white hover:border-slate-300"
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-semibold text-slate-900">{opt.label}</span>
                <span className="text-xs font-medium text-slate-500">{opt.targetTime}</span>
              </div>
              <div className="text-xs font-medium text-indigo-600 mt-0.5">{opt.maxTime}</div>
              <p className="mt-1 text-xs text-slate-500">{opt.desc}</p>
            </button>
          ))}
        </div>
      </section>

      {/* Difficulty Selection */}
      <section className="space-y-3" aria-labelledby="difficulty-heading">
        <div className="flex items-baseline justify-between">
          <h2 id="difficulty-heading" className="text-sm font-semibold uppercase tracking-wide text-slate-500">
            4. Starting Difficulty
          </h2>
          <span className="text-xs text-slate-400">Calibrates initial pushback & depth</span>
        </div>
        <div role="radiogroup" aria-labelledby="difficulty-heading" className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-3">
          {DIFFICULTIES.map((opt) => (
            <button
              key={opt.value}
              type="button"
              role="radio"
              aria-checked={difficulty === opt.value}
              onClick={() => setDifficulty(opt.value)}
              className={`rounded-lg border p-3 text-left transition min-h-[52px] focus-visible:ring-2 focus-visible:ring-indigo-600 focus-visible:ring-offset-2 ${
                difficulty === opt.value
                  ? "border-indigo-600 bg-indigo-50/70 ring-1 ring-indigo-600"
                  : "border-slate-200 bg-white hover:border-slate-300"
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-semibold text-slate-900 text-sm">{opt.label}</span>
                {difficulty === opt.value && (
                  <span className="text-[10px] font-semibold text-indigo-600" aria-hidden="true">Selected</span>
                )}
              </div>
              <p className="mt-1 text-xs text-slate-500 leading-snug">{opt.desc}</p>
            </button>
          ))}
        </div>
      </section>

      {/* Modality Selection */}
      <section className="space-y-3" aria-labelledby="modality-heading">
        <h2 id="modality-heading" className="text-sm font-semibold uppercase tracking-wide text-slate-500">
          5. Modality
        </h2>
        <div role="radiogroup" aria-labelledby="modality-heading" className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {MODALITIES.map((opt) => (
            <button
              key={opt.value}
              type="button"
              role="radio"
              aria-checked={modality === opt.value}
              onClick={() => setModality(opt.value)}
              className={`rounded-lg border p-4 text-left transition min-h-[52px] focus-visible:ring-2 focus-visible:ring-indigo-600 focus-visible:ring-offset-2 ${
                modality === opt.value
                  ? "border-indigo-600 bg-indigo-50/70 ring-1 ring-indigo-600"
                  : "border-slate-200 bg-white hover:border-slate-300"
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-semibold text-slate-900">{opt.label}</span>
                <span className={`text-xs px-2 py-0.5 rounded font-medium ${
                  opt.value === "voice" ? "bg-indigo-100 text-indigo-700" : "bg-slate-100 text-slate-600"
                }`}>
                  {opt.badge}
                </span>
              </div>
              <p className="mt-1 text-sm text-slate-500">{opt.desc}</p>
            </button>
          ))}
        </div>
      </section>

      {/* Optional Resume & JD Section */}
      <section className="space-y-3 border-t border-slate-200 pt-6" aria-labelledby="resume-jd-heading">
        <div className="flex items-center justify-between">
          <div>
            <h2 id="resume-jd-heading" className="text-sm font-semibold uppercase tracking-wide text-slate-500">
              Personalize with Resume & JD (Optional)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Extract evidence from your background to ground behavioral & pushback questions.
            </p>
          </div>
          <button
            type="button"
            aria-expanded={showProfileInput}
            aria-controls="profile-input-fields"
            onClick={() => setShowProfileInput(!showProfileInput)}
            className="text-xs font-semibold text-indigo-600 hover:text-indigo-800 p-1.5 rounded focus-visible:ring-2 focus-visible:ring-indigo-600"
          >
            {showProfileInput ? "Hide Fields" : hasProfileInput ? "Edit Resume/JD" : "+ Add Resume / JD"}
          </button>
        </div>

        {showProfileInput && (
          <div id="profile-input-fields" className="space-y-4 rounded-lg bg-slate-50 p-4 border border-slate-200">
            <div>
              <label htmlFor="resume-text" className="block text-xs font-semibold uppercase text-slate-600 mb-1">
                Resume (Paste plain text)
              </label>
              <textarea
                id="resume-text"
                value={resumeText}
                onChange={(e) => setResumeText(e.target.value)}
                className="w-full h-28 p-2.5 text-sm border rounded-lg bg-white focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
                placeholder="Paste your resume experience and project claims..."
              />
            </div>

            <div>
              <label htmlFor="jd-text" className="block text-xs font-semibold uppercase text-slate-600 mb-1">
                Target Job Description (Paste plain text)
              </label>
              <textarea
                id="jd-text"
                value={jdText}
                onChange={(e) => setJdText(e.target.value)}
                className="w-full h-24 p-2.5 text-sm border rounded-lg bg-white focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
                placeholder="Paste the job description or role requirements..."
              />
            </div>
          </div>
        )}
      </section>

      {/* Action Button */}
      <div className="pt-2">
        <button
          type="button"
          onClick={handleContinue}
          disabled={extractProfileMutation.isPending}
          className="w-full min-h-[48px] rounded-lg bg-indigo-600 px-4 py-3 font-semibold text-white transition hover:bg-indigo-700 disabled:opacity-60 shadow-sm focus-visible:ring-2 focus-visible:ring-indigo-600 focus-visible:ring-offset-2"
        >
          {extractProfileMutation.isPending
            ? "Extracting Profile Evidence…"
            : hasProfileInput
              ? "Extract & Review Profile"
              : "Continue to Readiness Check"}
        </button>

        {extractProfileMutation.isError && (
          <p role="alert" className="mt-2 text-sm text-red-600 text-center">
            {(extractProfileMutation.error as Error).message}
          </p>
        )}
      </div>
    </div>
  );
}
