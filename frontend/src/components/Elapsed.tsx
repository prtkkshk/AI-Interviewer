import { useEffect, useState } from "react";

/**
 * A turn can take 20-60s (several sequential LLM calls per turn). A bare spinner
 * with no sense of elapsed time reads as "broken", so we show the clock and say
 * what is happening, and add a reassurance line once it runs long.
 *
 * The elapsed count is local state, so remounting this component (parents give it
 * a `key` tied to the current turn) restarts it from 0 for every new question.
 * When `onCancel` is provided, a manual escape hatch appears once the wait has
 * clearly overrun, so a stuck submission never traps the candidate.
 */
export function Elapsed({
  label,
  onCancel,
}: {
  label: string | ((seconds: number) => string);
  onCancel?: () => void;
}) {
  const [seconds, setSeconds] = useState(0);

  useEffect(() => {
    const timer = setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => clearInterval(timer);
  }, []);

  const displayLabel = typeof label === "function" ? label(seconds) : label;

  return (
    <div className="flex flex-wrap items-center gap-3 text-sm text-slate-500" role="status" aria-live="polite">
      <span className="h-2 w-2 animate-pulse rounded-full bg-indigo-500" />
      <span>
        {displayLabel} · {seconds}s
      </span>
      {seconds > 45 && (
        <span className="text-amber-600">
          Still working — this one is taking longer than usual.
        </span>
      )}
      {onCancel && seconds > 12 && (
        <button
          type="button"
          onClick={onCancel}
          className="rounded border border-slate-300 px-2 py-0.5 text-xs font-semibold text-slate-600 hover:bg-slate-100 transition focus-visible:ring-2 focus-visible:ring-indigo-600"
        >
          Cancel &amp; edit answer
        </button>
      )}
    </div>
  );
}
