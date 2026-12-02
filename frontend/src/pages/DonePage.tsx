import { useEffect, useState, useMemo } from "react";
import { FeedbackForm } from "../components/FeedbackForm";
import { Transcript } from "../components/Transcript";
import { api, v2Api, isV2Unavailable } from "../api/client";
import type { SessionOut, EvaluationReportResponse, DimensionResult } from "../types/api";

interface DonePageProps {
  session: SessionOut;
  onRestart: () => void;
}

export function DonePage({ session, onRestart }: DonePageProps) {
  const [report, setReport] = useState<EvaluationReportResponse | null>(null);
  const [isRetrying, setIsRetrying] = useState(false);
  const [copiedTranscript, setCopiedTranscript] = useState(false);
  // Overall polling deadline: after this the spinner is replaced with an
  // actionable retry instead of spinning forever (runtime-audit BUG-G2).
  const [pollDeadlineReached, setPollDeadlineReached] = useState(false);

  useEffect(() => {
    let timeoutId: number;
    let isSubscribed = true;
    let hasAttemptedTrigger = false;
    let pollAttempts = 0;
    const MAX_POLL_ATTEMPTS = 60; // ~2.5 min at 2.5s cadence

    setPollDeadlineReached(false);

    const triggerEvaluation = () =>
      v2Api.completeSession(session.id).catch((err) => {
        if (isV2Unavailable(err)) return api.completeSession(session.id);
        throw err;
      });

    const poll = async () => {
      pollAttempts++;
      try {
        let data: EvaluationReportResponse;
        try {
          data = await v2Api.getEvaluation(session.id);
        } catch (err: any) {
          const isNoJob =
            err?.status === 404 ||
            err?.code === "not_found" ||
            err?.message?.includes("404");
          if (isNoJob && !hasAttemptedTrigger) {
            // "No evaluation job yet" — create one once, then resume polling.
            hasAttemptedTrigger = true;
            await triggerEvaluation().catch(() => {});
            if (!isSubscribed) return;
            timeoutId = window.setTimeout(poll, 1500);
            return;
          }
          if (isNoJob && isV2Unavailable(err)) {
            data = await api.getEvaluation(session.id);
          } else {
            throw err;
          }
        }

        if (!isSubscribed) return;
        setReport(data);

        if (data.status === "queued" || data.status === "running") {
          if (pollAttempts < MAX_POLL_ATTEMPTS) {
            timeoutId = window.setTimeout(poll, 2500);
          } else {
            setPollDeadlineReached(true);
          }
        }
      } catch {
        if (!isSubscribed) return;
        if (!hasAttemptedTrigger) {
          hasAttemptedTrigger = true;
          await triggerEvaluation().catch(() => {});
        }
        if (pollAttempts < MAX_POLL_ATTEMPTS) {
          timeoutId = window.setTimeout(poll, 2500);
        } else {
          setPollDeadlineReached(true);
        }
      }
    };

    poll();
    return () => {
      isSubscribed = false;
      window.clearTimeout(timeoutId);
    };
  }, [session.id, isRetrying]);

  const handleRetryEvaluation = async () => {
    setIsRetrying(true);
    setReport(null);
    setPollDeadlineReached(false);
    try {
      await v2Api.completeSession(session.id).catch((err) => {
        if (isV2Unavailable(err)) return api.completeSession(session.id);
        throw err;
      });
    } catch {
      /* ignore if already complete */
    } finally {
      setIsRetrying(false);
    }
  };

  const handleCopyTranscript = async () => {
    if (!session.turns || session.turns.length === 0) return;
    const formatted = session.turns
      .map((t, idx) => {
        const typeLabel = t.turn_type.replace(/_/g, " ").toUpperCase();
        return `[Turn ${idx + 1} - ${typeLabel}]\nInterviewer: ${t.question_text}\nCandidate: ${
          t.answer_text || "(No answer recorded)"
        }\n`;
      })
      .join("\n---\n\n");

    try {
      await navigator.clipboard.writeText(formatted);
      setCopiedTranscript(true);
      setTimeout(() => setCopiedTranscript(false), 2000);
    } catch {
      /* fallback silent */
    }
  };

  // Helper mappings
  const getRoleLabel = (role: string) =>
    role === "pm" ? "Product Manager" : role === "ai_pm" ? "AI Product Manager" : role;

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

  const getTerminationCopy = (reason?: string | null) => {
    switch (reason) {
      case "candidate_end":
      case "candidate_ended":
      case "user_ended":
        return {
          title: "Interview Concluded Early",
          description:
            "You chose to end the interview early. Your completed responses were recorded and evaluated against the standard rubric.",
          badge: "Concluded Early",
          badgeColor: "bg-amber-100 text-amber-800 border-amber-200",
        };
      case "evidence_sufficient":
        return {
          title: "Assessment Completed",
          description:
            "Sufficient evidence was collected across all target competencies to complete the evaluation.",
          badge: "Full Assessment",
          badgeColor: "bg-emerald-100 text-emerald-800 border-emerald-200",
        };
      case "target_duration_reached":
      case "hard_max_reached":
        return {
          title: "Scheduled Duration Reached",
          description:
            "The interview reached its target duration and concluded gracefully.",
          badge: "Completed on Time",
          badgeColor: "bg-indigo-100 text-indigo-800 border-indigo-200",
        };
      case "safety_turn_budget":
        return {
          title: "Turn Budget Completed",
          description:
            "All planned interview turns were completed.",
          badge: "Completed",
          badgeColor: "bg-indigo-100 text-indigo-800 border-indigo-200",
        };
      case "cost_cap":
        return {
          title: "Resource Budget Reached",
          description:
            "Session concluded gracefully after completing allocated evaluation resources.",
          badge: "Completed",
          badgeColor: "bg-slate-100 text-slate-800 border-slate-200",
        };
      default:
        return {
          title: "Interview Complete",
          description:
            "All completed questions have been recorded and evaluated against universal and role-specific rubrics.",
          badge: "Completed",
          badgeColor: "bg-emerald-100 text-emerald-800 border-emerald-200",
        };
    }
  };

  const terminationInfo = getTerminationCopy(session.termination_reason);

  // Derived evaluation metrics
  const { scoredDimensions, compositeScore, strengths, weaknesses, totalVerifiedQuotes } =
    useMemo(() => {
      if (!report || report.status !== "succeeded" || !report.results) {
        return {
          scoredDimensions: [],
          compositeScore: null,
          strengths: [],
          weaknesses: [],
          totalVerifiedQuotes: 0,
        };
      }

      const scored = report.results.filter((r) => !r.abstained && r.score !== null);
      const avg =
        scored.length > 0
          ? scored.reduce((acc, curr) => acc + (curr.score || 0), 0) / scored.length
          : null;

      // Strengths: score >= 4
      const str = report.results
        .filter((r) => !r.abstained && r.score !== null && r.score >= 4)
        .sort((a, b) => (b.score || 0) - (a.score || 0));

      // Weaknesses / Growth areas: score <= 3 or abstained
      const wkn = report.results
        .filter((r) => r.abstained || (r.score !== null && r.score <= 3))
        .sort((a, b) => (a.score || 0) - (b.score || 0));

      const quotesCount = report.results.reduce(
        (acc, r) => acc + (r.evidence ? r.evidence.length : 0),
        0
      );

      return {
        scoredDimensions: scored,
        compositeScore: avg !== null ? Number(avg.toFixed(1)) : null,
        strengths: str,
        weaknesses: wkn,
        totalVerifiedQuotes: quotesCount,
      };
    }, [report]);

  const getScoreRating = (score: number) => {
    if (score >= 4.5) return { label: "Outstanding", color: "text-emerald-700 bg-emerald-50 border-emerald-200" };
    if (score >= 3.5) return { label: "Strong Performance", color: "text-indigo-700 bg-indigo-50 border-indigo-200" };
    if (score >= 2.5) return { label: "Developing", color: "text-amber-700 bg-amber-50 border-amber-200" };
    return { label: "Needs Improvement", color: "text-rose-700 bg-rose-50 border-rose-200" };
  };

  const answeredCount = session.turns
    ? session.turns.filter((t) => t.answer_text !== null).length
    : session.answered_count || 0;

  return (
    <div className="mx-auto max-w-4xl space-y-8 p-4 md:p-8 font-sans">
      {/* Top Header Card */}
      <header className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2.5">
              <span className="text-2xl">📊</span>
              <h1 className="text-2xl font-bold tracking-tight text-slate-900">
                Performance & Evaluation Report
              </h1>
            </div>
            <p className="text-sm text-slate-600">
              Candidate assessment for <span className="font-semibold text-slate-800">{getRoleLabel(session.role)}</span> ({getModeLabel(session.mode)} Mode)
            </p>
          </div>

          <div className="flex items-center gap-2 self-start sm:self-center">
            <span
              className={`rounded-full border px-3 py-1 text-xs font-semibold uppercase tracking-wider ${terminationInfo.badgeColor}`}
            >
              {terminationInfo.badge}
            </span>
          </div>
        </div>

        {/* Metadata Pills */}
        <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-slate-100 text-xs text-slate-600">
          <span className="rounded-md bg-slate-100 px-2.5 py-1 font-medium text-slate-700">
            Role: {getRoleLabel(session.role)}
          </span>
          <span className="rounded-md bg-slate-100 px-2.5 py-1 font-medium text-slate-700">
            Mode: {getModeLabel(session.mode)}
          </span>
          {session.depth && (
            <span className="rounded-md bg-slate-100 px-2.5 py-1 font-medium capitalize text-slate-700">
              Depth: {session.depth}
            </span>
          )}
          {session.difficulty_label && (
            <span className="rounded-md bg-slate-100 px-2.5 py-1 font-medium capitalize text-slate-700">
              Difficulty: {session.difficulty_label}
            </span>
          )}
          {session.modality && (
            <span className="rounded-md bg-slate-100 px-2.5 py-1 font-medium capitalize text-slate-700">
              Modality: {session.modality}
            </span>
          )}
          <span className="rounded-md bg-indigo-50 border border-indigo-100 px-2.5 py-1 font-medium text-indigo-700">
            {answeredCount} of {session.target_turns || session.turns?.length || 6} Questions Answered
          </span>
        </div>
      </header>

      {/* Termination Context Card */}
      <section className="rounded-xl border border-slate-200 bg-slate-50/80 p-5 space-y-1.5 shadow-xs">
        <h2 className="text-xs font-bold uppercase tracking-wider text-slate-500">
          Session Termination Context
        </h2>
        <h3 className="font-semibold text-slate-900 text-sm">
          {terminationInfo.title}
        </h3>
        <p className="text-sm text-slate-600 leading-relaxed">
          {terminationInfo.description}
        </p>
      </section>

      {/* Discovered Findings (Metrics Mode) */}
      {session.mode === "metrics" && session.revealed_findings && session.revealed_findings.length > 0 && (
        <section className="rounded-xl border border-indigo-200 bg-indigo-50/50 p-5 space-y-3 shadow-xs">
          <div className="flex items-center gap-2">
            <span className="text-indigo-600">🔍</span>
            <h3 className="font-semibold text-slate-900 text-sm">
              Discovered Findings & Root-Cause Clues
            </h3>
          </div>
          <p className="text-xs text-slate-600">
            Diagnostic clues uncovered during your metrics exploration:
          </p>
          <ul className="space-y-2">
            {session.revealed_findings.map((finding, idx) => (
              <li
                key={idx}
                className="flex items-start gap-2.5 rounded-lg border border-indigo-100 bg-white p-3 text-xs text-slate-800 shadow-2xs"
              >
                <span className="font-bold text-indigo-600">•</span>
                <span className="leading-relaxed">{finding}</span>
              </li>
            ))}
          </ul>
        </section>
      )}

      {/* Evaluation Section */}
      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs space-y-6">
        <div className="flex items-center justify-between">
          <h2 className="text-lg font-bold text-slate-900">
            Competency Assessment & Evidence
          </h2>
          {report && report.status === "succeeded" && (
            <span className="text-xs text-slate-500">
              {scoredDimensions.length} evaluated · {totalVerifiedQuotes} verified quotes
            </span>
          )}
        </div>

        {/* Polling deadline reached — offer an actionable retry instead of an
            endless spinner (runtime-audit BUG-G2). */}
        {pollDeadlineReached &&
          (!report || report.status === "queued" || report.status === "running") && (
            <div
              role="alert"
              className="rounded-xl border border-amber-300 bg-amber-50 p-6 space-y-3 text-center sm:text-left"
            >
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                <div>
                  <h3 className="font-semibold text-amber-900 text-base">
                    Evaluation is taking longer than expected
                  </h3>
                  <p className="text-xs text-amber-800 mt-1">
                    The background evaluation has not finished yet. You can retry it now
                    or review your transcript below and come back later.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={handleRetryEvaluation}
                  disabled={isRetrying}
                  className="shrink-0 rounded-lg bg-amber-700 px-4 py-2 text-sm font-semibold text-white hover:bg-amber-800 transition disabled:opacity-50 min-h-[40px] focus-visible:ring-2 focus-visible:ring-amber-700"
                >
                  {isRetrying ? "Retrying..." : "Retry Evaluation"}
                </button>
              </div>
            </div>
          )}

        {/* Loading / In Progress State */}
        {!pollDeadlineReached &&
          (!report || report.status === "queued" || report.status === "running") && (
          <div
            role="status"
            aria-live="polite"
            className="rounded-xl border border-dashed border-indigo-200 bg-indigo-50/40 p-8 text-center space-y-4"
          >
            <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-indigo-100 text-indigo-600" aria-hidden="true">
              <svg
                className="h-6 w-6 animate-spin"
                xmlns="http://www.w3.org/2000/svg"
                fill="none"
                viewBox="0 0 24 24"
              >
                <circle
                  className="opacity-25"
                  cx="12"
                  cy="12"
                  r="10"
                  stroke="currentColor"
                  strokeWidth="4"
                />
                <path
                  className="opacity-75"
                  fill="currentColor"
                  d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"
                />
              </svg>
            </div>

            <div className="space-y-1">
              <h3 className="font-semibold text-slate-900">
                The evaluator is analyzing your interview... ({report?.progress || 0}%)
              </h3>
              <p className="text-xs text-slate-600 max-w-md mx-auto">
                Responses are being scored against universal and role rubrics. Extracted evidence quotes are verified strictly against the transcript before appearing in your report.
              </p>
            </div>

            {/* Accessible Progress Bar */}
            <div className="mx-auto max-w-md">
              <div
                role="progressbar"
                aria-valuenow={report?.progress || 0}
                aria-valuemin={0}
                aria-valuemax={100}
                aria-label="Evaluation progress"
                className="h-2.5 w-full overflow-hidden rounded-full bg-slate-200"
              >
                <div
                  className="h-full bg-indigo-600 transition-all duration-500 ease-out"
                  style={{ width: `${Math.max(report?.progress || 0, 10)}%` }}
                />
              </div>
            </div>
          </div>
        )}

        {/* Failed State */}
        {report && report.status === "failed" && (
          <div role="alert" className="rounded-xl border border-red-200 bg-red-50 p-6 space-y-3 text-center sm:text-left">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
              <div>
                <h3 className="font-semibold text-red-900 text-base">Evaluation Failed</h3>
                <p className="text-xs text-red-700 mt-1">
                  The background evaluation pipeline encountered an issue. You can retry generating the evaluation or review your transcript below.
                </p>
              </div>
              <button
                type="button"
                onClick={handleRetryEvaluation}
                disabled={isRetrying}
                className="rounded-lg bg-red-600 px-4 py-2 text-xs font-semibold text-white hover:bg-red-700 transition disabled:opacity-50 min-h-[40px] focus-visible:ring-2 focus-visible:ring-red-600"
              >
                {isRetrying ? "Retrying..." : "Retry Evaluation"}
              </button>
            </div>
          </div>
        )}

        {/* Succeeded Report Content */}
        {report && report.status === "succeeded" && (
          <div className="space-y-8">
            {/* Overall Composite Score Banner */}
            <div className="rounded-xl border border-slate-200 bg-gradient-to-br from-slate-50 to-indigo-50/30 p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-6">
              <div className="space-y-1.5">
                <div className="text-xs font-bold uppercase tracking-wider text-slate-500">
                  Overall Performance
                </div>
                {compositeScore !== null ? (
                  <div className="flex items-baseline gap-3">
                    <span className="text-3xl font-extrabold tracking-tight text-slate-900">
                      {compositeScore}
                    </span>
                    <span className="text-sm font-medium text-slate-500">/ 5.0</span>
                    <span
                      className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${
                        getScoreRating(compositeScore).color
                      }`}
                    >
                      {getScoreRating(compositeScore).label}
                    </span>
                  </div>
                ) : (
                  <div className="text-lg font-semibold text-slate-700">
                    Evaluation Abstained
                  </div>
                )}
                <p className="text-xs text-slate-600">
                  {compositeScore !== null
                    ? `Composite average across ${scoredDimensions.length} scored dimensions with verified transcript evidence.`
                    : "Not enough verifiable candidate responses were present to compute a composite score."}
                </p>
              </div>

              {/* Verified Quote Badge */}
              <div className="flex flex-col sm:items-end gap-1 text-xs text-slate-500">
                <span className="inline-flex items-center gap-1.5 font-medium text-indigo-700 bg-indigo-50 border border-indigo-100 px-3 py-1 rounded-full">
                  <span>✓</span> {totalVerifiedQuotes} Verified Evidence Quotes
                </span>
                <span className="text-[11px] text-slate-400">Zero unverified quotes displayed</span>
              </div>
            </div>

            {/* Strengths and Growth Areas Grid */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {/* Strengths Column */}
              <div className="rounded-xl border border-emerald-200 bg-emerald-50/30 p-5 space-y-4">
                <div className="flex items-center gap-2">
                  <span className="flex h-6 w-6 items-center justify-center rounded-full bg-emerald-100 text-emerald-700 text-xs font-bold">
                    ✓
                  </span>
                  <h3 className="font-bold text-slate-900 text-sm">Key Strengths</h3>
                </div>

                {strengths.length > 0 ? (
                  <div className="space-y-4">
                    {strengths.map((st, idx) => (
                      <div key={idx} className="rounded-lg border border-emerald-100 bg-white p-4 space-y-2 shadow-2xs">
                        <div className="flex items-center justify-between">
                          <h4 className="font-semibold text-xs text-slate-900">{st.dimension}</h4>
                          <span className="rounded-full bg-emerald-100 px-2 py-0.5 text-[11px] font-bold text-emerald-800">
                            Score: {st.score}/5
                          </span>
                        </div>
                        <p className="text-xs text-slate-700 leading-relaxed">{st.rationale}</p>
                        {st.evidence && st.evidence.length > 0 && (
                          <div className="mt-2 space-y-1.5 border-l-2 border-emerald-400 pl-2.5">
                            <span className="text-[10px] font-bold uppercase tracking-wider text-emerald-700">
                              Supporting Quote:
                            </span>
                            <p className="text-xs italic text-slate-600">
                              "{st.evidence[0].quote}"
                            </p>
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="text-xs text-slate-500 italic">
                    No dimensions met the strength threshold for this interview.
                  </p>
                )}
              </div>

              {/* Areas for Growth Column */}
              <div className="rounded-xl border border-amber-200 bg-amber-50/30 p-5 space-y-4">
                <div className="flex items-center gap-2">
                  <span className="flex h-6 w-6 items-center justify-center rounded-full bg-amber-100 text-amber-700 text-xs font-bold">
                    ↗
                  </span>
                  <h3 className="font-bold text-slate-900 text-sm">Areas for Growth</h3>
                </div>

                {weaknesses.length > 0 ? (
                  <div className="space-y-4">
                    {weaknesses.map((wk, idx) => (
                      <div key={idx} className="rounded-lg border border-amber-100 bg-white p-4 space-y-2 shadow-2xs">
                        <div className="flex items-center justify-between">
                          <h4 className="font-semibold text-xs text-slate-900">{wk.dimension}</h4>
                          {wk.abstained ? (
                            <span className="rounded-full bg-slate-200 px-2 py-0.5 text-[11px] font-bold text-slate-700">
                              Abstained
                            </span>
                          ) : (
                            <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-bold text-amber-800">
                              Score: {wk.score}/5
                            </span>
                          )}
                        </div>
                        <p className="text-xs text-slate-700 leading-relaxed">{wk.rationale}</p>
                        {wk.evidence && wk.evidence.length > 0 && (
                          <div className="mt-2 space-y-1.5 border-l-2 border-amber-400 pl-2.5">
                            <span className="text-[10px] font-bold uppercase tracking-wider text-amber-700">
                              Transcript Reference:
                            </span>
                            <p className="text-xs italic text-slate-600">
                              "{wk.evidence[0].quote}"
                            </p>
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="text-xs text-slate-500 italic">
                    Strong performance demonstrated across all evaluated dimensions.
                  </p>
                )}
              </div>
            </div>

            {/* Detailed Competency Breakdown */}
            <div className="space-y-4 pt-4 border-t border-slate-200">
              <h3 className="font-bold text-slate-900 text-base">
                Detailed Competency Breakdown
              </h3>
              <p className="text-xs text-slate-600">
                Comprehensive score rationale and verified transcript quotes for each evaluated dimension:
              </p>

              <div className="space-y-4">
                {report.results.map((r: DimensionResult, idx: number) => (
                  <div
                    key={idx}
                    className="rounded-xl border border-slate-200 bg-slate-50/50 p-5 space-y-3"
                  >
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                      <div className="flex items-center gap-2.5">
                        <h4 className="font-bold text-slate-900 text-sm">{r.dimension}</h4>
                        {r.confidence === "low" && (
                          <span className="rounded-full bg-amber-100 border border-amber-200 px-2 py-0.5 text-[10px] font-semibold text-amber-800">
                            Low Confidence
                          </span>
                        )}
                        {r.confidence === "medium" && (
                          <span className="rounded-full bg-blue-50 border border-blue-200 px-2 py-0.5 text-[10px] font-semibold text-blue-700">
                            Medium Confidence
                          </span>
                        )}
                      </div>

                      <div>
                        {r.abstained ? (
                          <span className="rounded-full bg-slate-200 px-3 py-1 text-xs font-bold text-slate-700">
                            Abstained
                          </span>
                        ) : (
                          <span className="rounded-full bg-indigo-100 px-3 py-1 text-xs font-bold text-indigo-700 border border-indigo-200">
                            Score: {r.score} / 5
                          </span>
                        )}
                      </div>
                    </div>

                    {/* Low confidence callout */}
                    {r.confidence === "low" && (
                      <div className="rounded-md bg-amber-50 border border-amber-200 p-3 text-xs text-amber-900">
                        <strong>Low Confidence Assessment:</strong> The evaluator found limited verifiable evidence in the candidate answers to score this dimension with high certainty.
                      </div>
                    )}

                    {/* Rationale */}
                    <p className="text-xs text-slate-700 leading-relaxed whitespace-pre-wrap">
                      {r.rationale}
                    </p>

                    {/* Verified Evidence Quotes */}
                    <div className="pt-2">
                      <h5 className="text-[11px] font-bold uppercase tracking-wider text-slate-500 mb-2">
                        Verified Evidence Quotes
                      </h5>
                      {r.evidence && r.evidence.length > 0 ? (
                        <ul className="space-y-2">
                          {r.evidence.map((ev, eIdx) => (
                            <li
                              key={eIdx}
                              className="rounded-lg border border-indigo-100 bg-white p-3 text-xs text-slate-700 border-l-3 border-l-indigo-500 shadow-2xs"
                            >
                              <p className="italic">"{ev.quote}"</p>
                              <div className="mt-1 flex items-center gap-2 text-[10px] text-slate-400">
                                <span>✓ Verified against transcript</span>
                                {ev.turn_id && <span>(Turn ID: {ev.turn_id})</span>}
                              </div>
                            </li>
                          ))}
                        </ul>
                      ) : (
                        <p className="text-xs text-slate-400 italic">
                          No verified quotes extracted from transcript for this dimension.
                        </p>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </section>

      {/* Worth Being Ready For (Guardrails & Resume Checks) */}
      {report && report.status === "succeeded" && report.guardrails && report.guardrails.length > 0 && (
        <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs space-y-4">
          <div className="flex items-center gap-2">
            <span className="text-amber-600">💡</span>
            <h2 className="font-bold text-slate-900 text-base">
              Worth Being Ready For
            </h2>
          </div>
          <p className="text-xs text-slate-500">
            These observations never penalize your score — they highlight specific areas a hiring team might probe further.
          </p>
          <ul className="space-y-3">
            {report.guardrails.map((g, idx) => (
              <li
                key={idx}
                className="rounded-xl border border-slate-200 bg-slate-50 p-4 text-xs text-slate-700 space-y-1.5"
              >
                <p className="font-semibold text-slate-900">{g.message}</p>
                {g.advice && <p className="text-slate-600 leading-relaxed">{g.advice}</p>}
              </li>
            ))}
          </ul>
        </section>
      )}

      {/* Feedback Submission Form */}
      <FeedbackForm sessionId={session.id} />

      {/* Full Transcript Section */}
      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs space-y-4">
        <div className="flex items-center justify-between">
          <div className="space-y-0.5">
            <h2 className="font-bold text-slate-900 text-base">
              Full Interview Transcript
            </h2>
            <p className="text-xs text-slate-500">
              Complete chronological record of all questions, pushbacks, and your submitted answers.
            </p>
          </div>
          <button
            type="button"
            onClick={handleCopyTranscript}
            aria-label="Copy full interview transcript to clipboard"
            className="rounded-lg border border-slate-200 px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 transition min-h-[36px] focus-visible:ring-2 focus-visible:ring-indigo-600"
          >
            {copiedTranscript ? "✓ Copied to clipboard!" : "Copy Transcript"}
          </button>
        </div>

        <div className="pt-2">
          <Transcript turns={session.turns || []} />
        </div>
      </section>

      {/* Footer Navigation Controls */}
      <footer className="flex flex-col sm:flex-row items-center justify-between gap-4 pt-4 pb-8">
        <button
          type="button"
          onClick={onRestart}
          className="w-full sm:w-auto rounded-xl bg-indigo-600 px-6 py-3 font-semibold text-white shadow-xs hover:bg-indigo-700 transition text-sm min-h-[48px] focus-visible:ring-2 focus-visible:ring-indigo-600 focus-visible:ring-offset-2"
        >
          Start Another Interview
        </button>

        <span className="text-xs text-slate-400">
          Session ID: <code className="font-mono text-[11px]">{session.id}</code>
        </span>
      </footer>
    </div>
  );
}
