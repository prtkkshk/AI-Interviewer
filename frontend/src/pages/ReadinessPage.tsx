import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { v2Api } from "../api/client";
import type { InterviewConfig, ProfileResponse, SessionOut } from "../types/api";

export function ReadinessPage({
  config,
  profile,
  onSessionStarted,
  onBackToConfig,
}: {
  config: InterviewConfig;
  profile: ProfileResponse | null;
  onSessionStarted: (session: SessionOut) => void;
  onBackToConfig: () => void;
}) {
  const [micStatus, setMicStatus] = useState<"untested" | "testing" | "granted" | "denied">("untested");
  const [selectedModality, setSelectedModality] = useState(config.modality);
  const [startError, setStartError] = useState<string | null>(null);

  const testMicrophone = async () => {
    setMicStatus("testing");
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setMicStatus("denied");
        return;
      }
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      stream.getTracks().forEach((track) => track.stop());
      setMicStatus("granted");
    } catch {
      setMicStatus("denied");
    }
  };

  const startInterview = useMutation({
    mutationFn: async () => {
      setStartError(null);
      // Create V2 session with complete configuration
      const v2Session = await v2Api.createSession({
        role: config.role,
        mode: config.mode,
        depth: config.depth,
        starting_difficulty: config.difficulty,
        modality: selectedModality,
        profile_id: profile?.id || config.profileId || null,
        jd_text: config.jdText || null,
      });

      // Map to SessionOut format for UI compatibility
      const sessionOut: SessionOut = {
        id: v2Session.id,
        role: v2Session.role as any,
        mode: v2Session.mode as any,
        status: v2Session.status,
        target_turns: v2Session.max_turns || 6,
        answered_count: v2Session.total_turns_completed || 0,
        current_index: v2Session.current_turn_index || 0,
        model_name: "v2-engine",
        created_at: v2Session.created_at,
        started_at: v2Session.started_at,
        ended_at: v2Session.ended_at,
        turns: v2Session.turns || [],
        revealed_findings: [],
        depth: v2Session.depth,
        difficulty_label: v2Session.difficulty_label,
        modality: v2Session.modality,
        target_duration_minutes: v2Session.target_duration_minutes,
        max_turns: v2Session.max_turns,
        status_message: v2Session.status_message,
        total_turns_completed: v2Session.total_turns_completed,
      };

      return sessionOut;
    },
    onSuccess: (session) => {
      onSessionStarted(session);
    },
    onError: (err: Error) => {
      setStartError(err.message || "Failed to initialize interview session");
    },
  });

  const getRoleLabel = (role: string) =>
    role === "pm" ? "Product Manager" : "AI Product Manager";

  const getModeLabel = (mode: string) => {
    switch (mode) {
      case "product_sense":
        return "Product Sense";
      case "metrics":
        return "Execution / Metrics";
      case "behavioral":
        return "Behavioral";
      default:
        return "Standard";
    }
  };

  const getDepthLabel = (depth: string) => {
    switch (depth) {
      case "short":
        return "Short (~20 min)";
      case "complete":
      case "expert":
        return "Complete (~60 min)";
      default:
        return "Medium (30–35 min)";
    }
  };

  return (
    <div className="mx-auto max-w-2xl space-y-8 p-6 md:p-8">
      <header>
        <button
          type="button"
          onClick={onBackToConfig}
          className="text-sm font-medium text-slate-500 hover:text-slate-800 mb-4 inline-flex items-center gap-1"
        >
          <span>&larr;</span> Back to Setup
        </button>
        <h1 className="text-3xl font-semibold tracking-tight text-slate-900">
          Ready to Begin
        </h1>
        <p className="mt-2 text-slate-600">
          Confirm your interview configuration and environment before launching the session.
        </p>
      </header>

      {/* Configuration Summary Card */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs space-y-4">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-500">
          Session Configuration
        </h2>

        <div className="grid grid-cols-2 gap-4 text-sm">
          <div>
            <span className="text-slate-500 text-xs uppercase block">Target Role</span>
            <span className="font-medium text-slate-900">{getRoleLabel(config.role)}</span>
          </div>

          <div>
            <span className="text-slate-500 text-xs uppercase block">Interview Mode</span>
            <span className="font-medium text-slate-900">{getModeLabel(config.mode)}</span>
          </div>

          <div>
            <span className="text-slate-500 text-xs uppercase block">Depth & Pacing</span>
            <span className="font-medium text-slate-900">{getDepthLabel(config.depth)}</span>
          </div>

          <div>
            <span className="text-slate-500 text-xs uppercase block">Starting Difficulty</span>
            <span className="font-medium text-slate-900 capitalize">{config.difficulty}</span>
          </div>

          <div>
            <span className="text-slate-500 text-xs uppercase block">Candidate Profile</span>
            <span className="font-medium text-slate-900">
              {profile?.is_approved ? (
                <span className="text-emerald-700 font-semibold inline-flex items-center gap-1">
                  <span>✓</span> Approved Snapshot
                </span>
              ) : (
                "Standard Calibration"
              )}
            </span>
          </div>

          <div>
            <span className="text-slate-500 text-xs uppercase block">Active Modality</span>
            <span className="font-medium text-slate-900 capitalize">
              {selectedModality === "voice" ? "Voice (Push-to-Talk)" : "Text"}
            </span>
          </div>
        </div>
      </section>

      {/* Modality & Hardware Readiness Check */}
      {selectedModality === "voice" ? (
        <section className="rounded-xl border border-indigo-200 bg-indigo-50/70 p-6 space-y-4" aria-labelledby="voice-check-heading">
          <div className="flex items-center justify-between">
            <h3 id="voice-check-heading" className="font-semibold text-indigo-950 text-sm flex items-center gap-2">
              <span aria-hidden="true">🎙️</span> Voice Interview Check
            </h3>
            <button
              type="button"
              onClick={() => setSelectedModality("text")}
              className="text-xs font-semibold text-indigo-700 hover:text-indigo-900 underline p-1 rounded focus-visible:ring-2 focus-visible:ring-indigo-600"
            >
              Switch to Text Mode
            </button>
          </div>

          <p className="text-sm text-indigo-900">
            During the interview, press and hold <kbd className="px-2 py-0.5 bg-white border border-indigo-200 rounded text-xs font-semibold shadow-xs">Spacebar</kbd> or click the PTT button to record your response. Release when finished.
          </p>

          <div className="flex items-center justify-between pt-2 border-t border-indigo-200/60" role="status" aria-live="polite">
            <div>
              <span className="text-xs font-semibold uppercase text-indigo-900">Microphone Status</span>
              <p className="text-xs text-indigo-800">
                {micStatus === "granted"
                  ? "✓ Microphone access verified"
                  : micStatus === "denied"
                    ? "⚠️ Microphone access denied. Please allow microphone permissions or switch to text mode."
                    : micStatus === "testing"
                      ? "Testing microphone access..."
                      : "Optional: verify browser microphone access"}
              </p>
            </div>

            <button
              type="button"
              onClick={testMicrophone}
              disabled={micStatus === "testing"}
              aria-label={micStatus === "granted" ? "Microphone verified" : "Test microphone access"}
              className={`px-3.5 py-2 rounded text-xs font-semibold transition min-h-[40px] focus-visible:ring-2 focus-visible:ring-indigo-600 ${
                micStatus === "granted"
                  ? "bg-emerald-600 text-white"
                  : "bg-indigo-600 hover:bg-indigo-700 text-white"
              }`}
            >
              {micStatus === "granted" ? "Microphone OK ✓" : micStatus === "testing" ? "Testing..." : "Test Mic"}
            </button>
          </div>
        </section>
      ) : (
        <section className="rounded-xl border border-slate-200 bg-slate-50 p-6 space-y-3" aria-labelledby="text-check-heading">
          <div className="flex items-center justify-between">
            <h3 id="text-check-heading" className="font-semibold text-slate-800 text-sm flex items-center gap-2">
              <span aria-hidden="true">⌨️</span> Text Mode Selected
            </h3>
            <button
              type="button"
              onClick={() => setSelectedModality("voice")}
              className="text-xs font-semibold text-indigo-600 hover:text-indigo-800 underline p-1 rounded focus-visible:ring-2 focus-visible:ring-indigo-600"
            >
              Switch to Voice Mode
            </button>
          </div>
          <p className="text-sm text-slate-600">
            You will type answers in the interview console. You can use <kbd className="px-1.5 py-0.5 bg-white border border-slate-300 rounded text-xs font-mono">Ctrl</kbd> / <kbd className="px-1.5 py-0.5 bg-white border border-slate-300 rounded text-xs font-mono">Cmd</kbd> + <kbd className="px-1.5 py-0.5 bg-white border border-slate-300 rounded text-xs font-mono">Enter</kbd> to submit turns.
          </p>
        </section>
      )}

      {/* Start Button & Errors */}
      <div className="space-y-3 pt-2">
        <button
          type="button"
          onClick={() => startInterview.mutate()}
          disabled={startInterview.isPending}
          className="w-full min-h-[48px] rounded-lg bg-indigo-600 px-5 py-3.5 text-base font-semibold text-white transition hover:bg-indigo-700 disabled:opacity-60 shadow-sm focus-visible:ring-2 focus-visible:ring-indigo-600 focus-visible:ring-offset-2"
        >
          {startInterview.isPending ? "Initializing Interview..." : "I'm Ready — Begin Interview"}
        </button>

        {startError && (
          <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700">
            {startError}
          </div>
        )}
      </div>
    </div>
  );
}
