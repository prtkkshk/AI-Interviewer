import { useEffect, useRef } from "react";
import type { Turn } from "../types/api";

const TURN_LABEL: Record<string, string> = {
  main: "Interviewer Question",
  follow_up: "Interviewer Follow-up",
  pushback: "Interviewer Pushback",
  clue_reveal: "Interviewer Finding",
  system: "System Note",
};

function turnLabel(type: string): string {
  if (TURN_LABEL[type]) return TURN_LABEL[type];
  // e.g. "probe_assumption" -> "Interviewer Follow-up: assumption"
  const rest = type.replace(/^(probe|challenge)_/, "").replace(/_/g, " ");
  return rest && rest !== type ? `Interviewer Follow-up: ${rest}` : "Interviewer Follow-up";
}

export function Transcript({
  turns,
  autoScrollToLatest = false,
}: {
  turns: Turn[];
  // Live interview: scroll the newest turn into view as it arrives. On the
  // report page this must stay off, otherwise every reload yanks the viewport
  // down to the transcript section instead of leaving it at the top.
  autoScrollToLatest?: boolean;
}) {
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!autoScrollToLatest) return;
    if (typeof endRef.current?.scrollIntoView === "function") {
      endRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [turns.length, autoScrollToLatest]);

  return (
    <div role="log" aria-label="Interview conversation transcript" className="space-y-5">
      {turns.map((turn, idx) => (
        <article key={turn.id || idx} aria-label={`Turn ${idx + 1}`} className="space-y-2">
          <div
            className={`rounded-lg border p-4 shadow-xs ${
              turn.turn_type === "pushback"
                ? "border-amber-300 bg-amber-50"
                : "border-slate-200 bg-white"
            }`}
          >
            <div
              className={`mb-1 text-xs font-bold uppercase tracking-wide ${
                turn.turn_type === "pushback" ? "text-amber-800" : "text-indigo-600"
              }`}
            >
              {turnLabel(turn.turn_type)}
            </div>
            <p className="text-slate-900 leading-relaxed">{turn.question_text}</p>
          </div>
          {turn.answer_text && (
            <div className="ml-6 sm:ml-8 rounded-lg bg-slate-100 p-4 text-slate-800 border border-slate-200/60">
              <div className="mb-1 text-xs font-bold uppercase tracking-wide text-slate-500">
                You (Candidate)
              </div>
              <p className="whitespace-pre-wrap leading-relaxed">{turn.answer_text}</p>
            </div>
          )}
        </article>
      ))}
      <div ref={endRef} tabIndex={-1} />
    </div>
  );
}
