import type {
  LlmHealth,
  Mode,
  Role,
  SessionOut,
  SubmitAnswerResponse,
  ProfileResponse,
  StructuredProfile,
  V2PTTStartResponse,
  V2AudioTurnRequest,
  V2AudioTurnResponse,
  V2CreateInterviewRequest,
  V2SessionResponse,
  V2TurnResponse,
  V2PauseSessionResponse,
  V2ResumeSessionResponse,
  V2EndSessionResponse,
  EvaluationReportResponse,
} from "../types/api";

const BASE = "/api";

export interface ApiError extends Error {
  code?: string;
  status?: number;
}

/**
 * Whether an error from a V2 call means "V2 is genuinely unavailable" and a
 * legitimate V1 fallback is allowed. Runtime-audit GROUP I: a V2 4xx/5xx/timeout
 * /network failure/idempotency conflict must NOT silently downgrade the session
 * to V1 semantics — only a disabled engine or an absent route may.
 */
export function isV2Unavailable(err: unknown): boolean {
  const e = err as ApiError | undefined;
  if (!e) return false;
  if (e.code === "v2_not_enabled") return true;
  // A missing route returns a bare 404 ("Not Found") with no application code.
  // A 404 that carries a code (e.g. "not_found" for a missing session) is a real
  // error and would fail on V1 too — do not treat it as "V2 unavailable".
  if (e.status === 404 && !e.code) return true;
  return false;
}

/** Stable idempotency key for a candidate turn submission (runtime-audit F1). */
export function newClientTurnId(): string {
  try {
    if (typeof crypto !== "undefined" && crypto.randomUUID) return crypto.randomUUID();
  } catch {
    /* fall through */
  }
  return `ct_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
}

export interface RequestOptions extends RequestInit {
  timeoutMs?: number;
}

async function request<T>(path: string, init?: RequestOptions): Promise<T> {
  const timeoutMs = init?.timeoutMs ?? 120000;
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(`${BASE}${path}`, {
      headers: { "Content-Type": "application/json" },
      credentials: "include",
      signal: init?.signal ?? controller.signal,
      ...init,
    });
    if (!response.ok) {
      if (response.status === 401) {
        localStorage.removeItem("user");
        window.dispatchEvent(new Event("auth:unauthorized"));
      }
      const body = await response.json().catch(() => ({}));
      const message = body.message || body.detail || `Request failed (${response.status})`;
      const err = new Error(message) as ApiError;
      err.code = body.code || (response.status === 503 ? "llm_unavailable" : response.status === 429 ? "rate_limited" : undefined);
      err.status = response.status;
      throw err;
    }
    return (await response.json()) as Promise<T>;
  } catch (err: any) {
    if (err.name === "AbortError" || controller.signal.aborted) {
      const timeoutErr = new Error("Request timed out. Please try again.") as ApiError;
      timeoutErr.code = "timeout";
      timeoutErr.status = 408;
      throw timeoutErr;
    }
    throw err;
  } finally {
    clearTimeout(timeoutId);
  }
}

// V2 API
const V2_BASE = "/v2/sessions";

export const v2Api = {
  createSession: (payload: V2CreateInterviewRequest) =>
    request<V2SessionResponse>(V2_BASE, {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getSession: (id: string) =>
    request<V2SessionResponse>(`${V2_BASE}/${id}`),

  pauseSession: (id: string, reason?: string) =>
    request<V2PauseSessionResponse>(`${V2_BASE}/${id}/pause`, {
      method: "POST",
      body: JSON.stringify({ reason }),
    }),

  resumeSession: (id: string) =>
    request<V2ResumeSessionResponse>(`${V2_BASE}/${id}/resume`, {
      method: "POST",
      body: JSON.stringify({}),
    }),

  endSession: (id: string, reason?: string) =>
    request<V2EndSessionResponse>(`${V2_BASE}/${id}/end`, {
      method: "POST",
      body: JSON.stringify({ reason }),
    }),

  completeSession: (id: string) =>
    request<V2SessionResponse>(`${V2_BASE}/${id}/complete`, {
      method: "POST",
    }),

  getEvaluation: (id: string) =>
    request<EvaluationReportResponse>(`${V2_BASE}/${id}/evaluation`),

  // Start the turn (returns immediately), then poll until the next question is ready.
  // Every HTTP request stays short, so proxies with request time limits are safe.
  submitAnswer: async (id: string, answerText: string, clientTurnId?: string): Promise<V2TurnResponse> => {
    const turnId = clientTurnId ?? `t-${Date.now()}-${Math.random().toString(36).slice(2)}`;
    const started = await request<{ turn_key: string }>(`${V2_BASE}/${id}/turns/start`, {
      method: "POST",
      body: JSON.stringify({ answer_text: answerText, client_turn_id: turnId }),
      timeoutMs: 20000,
    });
    const deadline = Date.now() + 180000;
    while (Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 1500));
      const res = await request<{ status: string; result: V2TurnResponse | null; error: { code?: string; message?: string } | null }>(
        `${V2_BASE}/${id}/turns/result/${encodeURIComponent(started.turn_key)}`,
        { timeoutMs: 20000 },
      );
      if (res.status === "done" && res.result) return res.result;
      if (res.status === "error") {
        const err = new Error(res.error?.message || "Something went wrong. Please try again.") as ApiError;
        err.code = res.error?.code;
        throw err;
      }
    }
    throw new Error("The interviewer took too long to respond. Please try again.");
  },

  submitAnswerSSE: (id: string, answerText: string, clientTurnId?: string): EventSource => {
    // Use fetch + ReadableStream for POST-based SSE (EventSource only supports GET)
    const abortController = new AbortController();
    const url = `${V2_BASE}/${id}/turns/stream`;

    fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "include",
      body: JSON.stringify({ answer_text: answerText, client_turn_id: clientTurnId }),
      signal: abortController.signal,
    })
      .then(async (response) => {
        if (!response.ok) return;
        const reader = response.body?.getReader();
        if (!reader) return;
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";
          for (const line of lines) {
            if (line.startsWith("data: ")) {
              try {
                const data = JSON.parse(line.slice(6));
                window.dispatchEvent(
                  new CustomEvent("sse", { detail: data })
                );
              } catch {
                /* ignore parse errors */
              }
            }
          }
        }
      })
      .catch(() => {
        /* abort or network error */
      });

    // Return a mock EventSource-like interface with abort capability
    return {
      close: () => abortController.abort(),
      ADDITIONNAL_UNDEFINED: undefined,
    } as unknown as EventSource;
  },

  // Voice API (Phase 7)
  pttStart: (id: string) =>
    request<V2PTTStartResponse>(`${V2_BASE}/${id}/ptt/start`, {
      method: "POST",
      body: JSON.stringify({ session_id: id }),
    }),

  submitAudioTurn: (id: string, payload: V2AudioTurnRequest) =>
    request<V2AudioTurnResponse>(`${V2_BASE}/${id}/audio`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};

export const api = {
  llmHealth: () => request<LlmHealth>("/health/llm"),

  createSession: (role: Role, mode: Mode, targetTurns: number, profileId?: string) =>
    request<SessionOut>("/sessions", {
      method: "POST",
      body: JSON.stringify({ role, mode, target_turns: targetTurns, profile_id: profileId }),
    }),

  getSession: (id: string) => request<SessionOut>(`/sessions/${id}`),

  deleteSession: (id: string) =>
    request<{ deleted: string }>(`/sessions/${id}`, { method: "DELETE" }),

  submitAnswer: (id: string, answerText: string) =>
    request<SubmitAnswerResponse>(`/sessions/${id}/turns`, {
      method: "POST",
      body: JSON.stringify({ answer_text: answerText }),
    }),

  completeSession: (id: string) =>
    request<SessionOut>(`/sessions/${id}/complete`, { method: "POST" }),

  getEvaluation: (id: string) =>
    request<EvaluationReportResponse>(`/sessions/${id}/evaluation`),
    
  createProfile: (resumeText: string, jdText: string) =>
    request<ProfileResponse>("/profiles", {
      method: "POST",
      body: JSON.stringify({ resume_text: resumeText, jd_text: jdText }),
    }),
    
  getProfile: (id: string) => request<ProfileResponse>(`/profiles/${id}`),
  
  updateProfile: (id: string, structuredProfile: StructuredProfile) =>
    request<ProfileResponse>(`/profiles/${id}`, {
      method: "PATCH",
      body: JSON.stringify({ structured_profile: structuredProfile }),
    }),
    
  approveProfile: (id: string) =>
    request<ProfileResponse>(`/profiles/${id}/approve`, { method: "POST" }),

  login: (data: any) =>
    request<any>("/auth/login", {
      method: "POST",
      body: JSON.stringify(data),
    }),

  register: (data: any) =>
    request<any>("/auth/register", {
      method: "POST",
      body: JSON.stringify(data),
    }),

  logout: () =>
    request<any>("/auth/logout", { method: "POST" }),

  deleteAccount: () =>
    request<any>("/auth/account", { method: "DELETE" }),

  getSessions: () =>
    request<import('../types/api').SessionHistoryResponse>("/sessions"),

  getCompetency: (role: string) =>
    request<import('../types/api').CompetencyResponse>(`/competency?role=${role}`),

  exportData: () =>
    request<Record<string, any>>("/export"),

  submitFeedback: (sessionId: string, data: import('../types/api').FeedbackCreate) =>
    request<import('../types/api').FeedbackResponse>(`/sessions/${sessionId}/feedback`, {
      method: "POST",
      body: JSON.stringify(data),
    }),

  getFeedback: (sessionId: string) =>
    request<import('../types/api').FeedbackResponse>(`/sessions/${sessionId}/feedback`),
};
