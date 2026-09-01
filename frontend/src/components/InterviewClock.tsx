import { useEffect, useMemo, useState } from "react";

/**
 * A wall-clock timer for the whole interview. It starts the moment the candidate
 * enters the room and keeps counting through thinking pauses, playback, and
 * recording — right up until the session is closed. The start instant is
 * persisted per session so a page reload does not restart the count.
 */
function resolveStartMs(sessionId: string, startedAt?: string | null): number {
  const key = `aic_interview_clock_start_${sessionId}`;
  try {
    const saved = localStorage.getItem(key);
    if (saved) {
      const parsed = parseInt(saved, 10);
      if (!Number.isNaN(parsed)) return parsed;
    }
  } catch {
    /* ignore */
  }

  let start = Date.now();
  if (startedAt) {
    const parsed = Date.parse(startedAt);
    if (!Number.isNaN(parsed)) start = parsed;
  }

  try {
    localStorage.setItem(key, String(start));
  } catch {
    /* ignore */
  }
  return start;
}

function format(ms: number): string {
  const total = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const pad = (n: number) => n.toString().padStart(2, "0");
  return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
}

export function InterviewClock({
  sessionId,
  startedAt,
}: {
  sessionId: string;
  startedAt?: string | null;
}) {
  const startMs = useMemo(
    () => resolveStartMs(sessionId, startedAt),
    [sessionId, startedAt]
  );
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);

  return (
    <div
      className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-100 px-2.5 py-1.5 font-mono text-sm font-semibold text-slate-700"
      role="timer"
      aria-label="Total interview time elapsed"
      title="Total interview time"
    >
      <svg
        xmlns="http://www.w3.org/2000/svg"
        className="h-3.5 w-3.5 text-slate-500"
        viewBox="0 0 20 20"
        fill="currentColor"
        aria-hidden="true"
      >
        <path
          fillRule="evenodd"
          d="M10 18a8 8 0 100-16 8 8 0 000 16zm1-12a1 1 0 10-2 0v4a1 1 0 00.293.707l2.828 2.829a1 1 0 101.415-1.415L11 9.586V6z"
          clipRule="evenodd"
        />
      </svg>
      <span>{format(now - startMs)}</span>
    </div>
  );
}
