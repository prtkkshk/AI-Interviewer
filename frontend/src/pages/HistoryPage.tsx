import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, v2Api } from "../api/client";
import type { SessionOut } from "../types/api";

export function HistoryPage({ onViewSession }: { onViewSession: (session: SessionOut) => void }) {
  const queryClient = useQueryClient();
  const { data, isLoading } = useQuery({
    queryKey: ["sessions"],
    queryFn: () => api.getSessions(),
  });

  // Which session row is currently showing its inline "confirm delete" prompt.
  const [confirmingId, setConfirmingId] = useState<string | null>(null);

  const deleteMutation = useMutation({
    mutationFn: (id: string) => api.deleteSession(id),
    onSuccess: (_res, id) => {
      // If the deleted session was the one queued for resume, drop the pointer
      // so a later reload doesn't try to reopen a session that no longer exists.
      if (localStorage.getItem("aic_active_session_id") === id) {
        localStorage.removeItem("aic_active_session_id");
      }
      setConfirmingId(null);
      queryClient.invalidateQueries({ queryKey: ["sessions"] });
    },
  });

  if (isLoading) {
    return (
      <div role="status" aria-live="polite" className="p-8 text-slate-500 text-center">
        Loading interview history...
      </div>
    );
  }

  return (
    <div className="max-w-4xl mx-auto p-4 sm:p-8">
      <h2 className="text-2xl font-bold mb-6 text-slate-900">Interview History</h2>
      {!data?.items || data.items.length === 0 ? (
        <p className="text-slate-600">No past sessions found.</p>
      ) : (
        <div className="space-y-4" role="list" aria-label="Past interview sessions">
          {data.items.map((s) => (
            <div
              key={s.id}
              role="listitem"
              className="bg-white p-6 rounded-xl shadow-xs flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4 border border-slate-200"
            >
              <div>
                <p className="font-semibold text-slate-900">
                  {s.role === "pm" ? "Product Manager" : "AI Product Manager"}
                </p>
                <p className="text-sm text-slate-600 capitalize">
                  {s.mode === "product_sense"
                    ? "Product Sense"
                    : s.mode === "metrics"
                    ? "Execution / Metrics"
                    : s.mode === "behavioral"
                    ? "Behavioral"
                    : s.mode}{" "}
                  Mode
                </p>
                <p className="text-xs text-slate-400 mt-1">
                  {s.started_at ? new Date(/(Z|[+-]\d\d:?\d\d)$/.test(s.started_at) ? s.started_at : `${s.started_at}Z`).toLocaleString(undefined, { day: "numeric", month: "short", year: "numeric", hour: "numeric", minute: "2-digit" }) : "Unknown date"}
                  {s.evaluation_status === "succeeded"
                    ? " (Evaluated)"
                    : s.evaluation_status === "running" || s.evaluation_status === "queued"
                    ? " (Evaluating…)"
                    : s.evaluation_status === "failed"
                    ? " (Evaluation failed)"
                    : s.status === "in_progress" || s.status === "created"
                    ? " (In progress)"
                    : s.status === "completed"
                    ? " (Completed)"
                    : ` (${String(s.status).replace(/_/g, " ")})`}
                </p>
              </div>
              <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2 w-full sm:w-auto">
                <button
                  type="button"
                  aria-label={
                    s.status === "in_progress" || s.status === "created"
                      ? `Resume interview session from ${s.started_at ? new Date(s.started_at).toLocaleDateString() : "session"}`
                      : `View evaluation report for ${s.role === "pm" ? "Product Manager" : "AI Product Manager"} session`
                  }
                  onClick={async () => {
                    try {
                      const sess = await api.getSession(s.id);
                      onViewSession(sess);
                    } catch (e) {
                      try {
                        const v2Sess = await v2Api.getSession(s.id);
                        const mappedSession: SessionOut = {
                          id: v2Sess.id,
                          role: v2Sess.role as any,
                          mode: v2Sess.mode as any,
                          status: v2Sess.status,
                          target_turns: v2Sess.max_turns || 6,
                          answered_count: v2Sess.total_turns_completed || 0,
                          current_index: v2Sess.current_turn_index || 0,
                          model_name: "v2-engine",
                          created_at: v2Sess.created_at,
                          started_at: v2Sess.started_at,
                          ended_at: v2Sess.ended_at,
                          turns: v2Sess.turns || [],
                          revealed_findings: [],
                          depth: v2Sess.depth,
                          difficulty_label: v2Sess.difficulty_label,
                          modality: v2Sess.modality,
                          target_duration_minutes: v2Sess.target_duration_minutes,
                          max_turns: v2Sess.max_turns,
                          status_message: v2Sess.status_message,
                          total_turns_completed: v2Sess.total_turns_completed,
                          termination_reason: v2Sess.termination_reason,
                        };
                        onViewSession(mappedSession);
                      } catch {
                        alert("Could not load session details");
                      }
                    }
                  }}
                  className={`w-full sm:w-auto px-4 py-2.5 rounded-lg font-medium text-sm transition min-h-[40px] focus-visible:ring-2 focus-visible:ring-indigo-600 ${
                    s.status === "in_progress" || s.status === "created"
                      ? "bg-indigo-600 text-white hover:bg-indigo-700"
                      : "bg-indigo-50 text-indigo-700 hover:bg-indigo-100 border border-indigo-200"
                  }`}
                >
                  {s.status === "in_progress" || s.status === "created"
                    ? "Resume Interview"
                    : "View Report"}
                </button>

                {confirmingId === s.id ? (
                  <div className="flex items-center gap-2 w-full sm:w-auto">
                    <button
                      type="button"
                      onClick={() => deleteMutation.mutate(s.id)}
                      disabled={deleteMutation.isPending}
                      aria-label="Confirm delete session"
                      className="flex-1 sm:flex-none px-3 py-2.5 rounded-lg font-medium text-sm transition min-h-[40px] bg-red-600 text-white hover:bg-red-700 disabled:opacity-60 focus-visible:ring-2 focus-visible:ring-red-600"
                    >
                      {deleteMutation.isPending ? "Deleting…" : "Confirm"}
                    </button>
                    <button
                      type="button"
                      onClick={() => setConfirmingId(null)}
                      disabled={deleteMutation.isPending}
                      aria-label="Cancel delete session"
                      className="flex-1 sm:flex-none px-3 py-2.5 rounded-lg font-medium text-sm transition min-h-[40px] bg-slate-100 text-slate-700 hover:bg-slate-200 focus-visible:ring-2 focus-visible:ring-indigo-600"
                    >
                      Cancel
                    </button>
                  </div>
                ) : (
                  <button
                    type="button"
                    onClick={() => {
                      setConfirmingId(s.id);
                      deleteMutation.reset();
                    }}
                    aria-label={`Delete ${s.role === "pm" ? "Product Manager" : "AI Product Manager"} session from ${s.started_at ? new Date(s.started_at).toLocaleDateString() : "history"}`}
                    className="w-full sm:w-auto px-4 py-2.5 rounded-lg font-medium text-sm transition min-h-[40px] bg-white text-red-600 border border-red-200 hover:bg-red-50 focus-visible:ring-2 focus-visible:ring-red-600"
                  >
                    Delete
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
      {deleteMutation.isError && (
        <p role="alert" className="text-sm text-red-600 mt-4">
          Could not delete the session. Please try again.
        </p>
      )}
    </div>
  );
}
