import { useEffect, useRef, useState } from "react";
import { StartPage } from "./pages/StartPage";
import { ProfilePage } from "./pages/ProfilePage";
import { ReadinessPage } from "./pages/ReadinessPage";
import { InterviewPage } from "./pages/InterviewPage";
import { DonePage } from "./pages/DonePage";
import AuthPage from "./pages/Auth";
import { useAuth } from "./AuthContext";
import { api, v2Api } from "./api/client";
import type { SessionOut, ProfileResponse, InterviewConfig } from "./types/api";

import { HistoryPage } from "./pages/HistoryPage";
import { CompetencyPage } from "./pages/CompetencyPage";

type View = "start" | "profile" | "readiness" | "interview" | "done" | "history" | "competency";

const VIEW_STORAGE_KEY = "aic_view";
const SESSION_STORAGE_KEY = "aic_active_session_id";

// Views that survive a page reload. "profile"/"readiness" are mid-flow steps that
// depend on in-memory state we don't rehydrate, so they are never persisted.
const PERSISTED_VIEWS: View[] = ["start", "history", "competency", "interview", "done"];

function readSavedView(): View | null {
  const v = localStorage.getItem(VIEW_STORAGE_KEY) as View | null;
  return v && PERSISTED_VIEWS.includes(v) ? v : null;
}

export default function App() {
  const { user, setUser } = useAuth();
  const [view, setView] = useState<View>(() => {
    const saved = readSavedView();
    if (!saved) return "start";
    // "interview"/"done" are only meaningful with a session to load — without
    // one, fall back to the start page instead of a broken screen.
    if ((saved === "interview" || saved === "done") && !localStorage.getItem(SESSION_STORAGE_KEY)) {
      return "start";
    }
    return saved;
  });

  // The view the user left on, captured once at mount — read here (during render,
  // before any effect) because the persistence effect below rewrites the stored
  // value on the first commit, which would otherwise race the resume effect.
  const initialSavedViewRef = useRef<View | null>(readSavedView());
  const [session, setSession] = useState<SessionOut | null>(null);
  const [profile, setProfile] = useState<ProfileResponse | null>(null);
  const [config, setConfig] = useState<InterviewConfig>({
    role: "pm",
    mode: "standard",
    depth: "medium",
    difficulty: "standard",
    modality: "text",
  });
  const [resuming, setResuming] = useState<boolean>(() => {
    const saved = readSavedView();
    // Only block the UI with the "Resuming…" spinner when the reload should land
    // the user back inside a session. On the New Session / History / Competency
    // pages a stale session pointer must not pull focus away.
    if (saved && saved !== "interview" && saved !== "done") return false;
    return Boolean(localStorage.getItem(SESSION_STORAGE_KEY));
  });

  // Persist the current view so a page reload stays where the user was.
  useEffect(() => {
    if (PERSISTED_VIEWS.includes(view)) {
      localStorage.setItem(VIEW_STORAGE_KEY, view);
    }
  }, [view]);

  // Resume active session on page reload
  useEffect(() => {
    if (!user) {
      setResuming(false);
      return;
    }
    const savedSessionId = localStorage.getItem(SESSION_STORAGE_KEY);
    if (!savedSessionId) {
      setResuming(false);
      return;
    }

    // Restore the exact view the user left on. Only steer them into the
    // interview/done screen when we don't have a persisted view (first load or
    // a pre-existing tab) or when that view already *is* interview/done — never
    // yank them off New Session / History / Competency on refresh.
    const savedView = initialSavedViewRef.current;
    const applyStatusView =
      savedView === null || savedView === "interview" || savedView === "done";

    const activeStatuses = ["in_progress", "created", "paused"];
    const doneStatuses = ["completed", "evaluating", "evaluated", "abandoned"];

    // V2 is the primary engine — read its canonical session first, so a resumed
    // V2 session keeps V2 semantics (runtime-audit GROUP I). Fall back to V1
    // only when V2 is genuinely unavailable / the id is not a V2 session.
    v2Api
      .getSession(savedSessionId)
      .then((v2Sess) => {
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
        };
        setSession(mappedSession);
        if (applyStatusView) {
          setView(activeStatuses.includes(v2Sess.status) ? "interview" : "done");
        }
      })
      .catch(() => {
        api
          .getSession(savedSessionId)
          .then((sess) => {
            setSession(sess);
            if (applyStatusView) {
              if (activeStatuses.includes(sess.status)) {
                setView("interview");
              } else if (doneStatuses.includes(sess.status)) {
                setView("done");
              }
            }
          })
          .catch(() => {
            localStorage.removeItem(SESSION_STORAGE_KEY);
            if (applyStatusView) {
              setView("start");
            }
          });
      })
      .finally(() => {
        setResuming(false);
      });
  }, [user]);

  if (!user) {
    return <AuthPage />;
  }

  const handleLogout = async () => {
    try {
      await api.logout();
    } finally {
      localStorage.removeItem("aic_active_session_id");
      localStorage.removeItem(VIEW_STORAGE_KEY);
      setUser(null);
    }
  };

  let content;
  if (resuming) {
    content = (
      <div className="flex flex-col items-center justify-center py-24 text-slate-500">
        <div className="w-8 h-8 border-4 border-indigo-600 border-t-transparent rounded-full animate-spin mb-4" />
        <p className="text-sm font-medium">Resuming interview session...</p>
      </div>
    );
  } else if (view === "start") {
    content = (
      <StartPage
        initialConfig={config}
        onProfileCreated={(createdProfile, cfg) => {
          setProfile(createdProfile);
          setConfig(cfg);
          setView("profile");
        }}
        onProceedToReadiness={(cfg) => {
          setConfig(cfg);
          setView("readiness");
        }}
      />
    );
  } else if (view === "profile" && profile) {
    content = (
      <ProfilePage
        profile={profile}
        config={config}
        onApproved={(approvedProfile, updatedCfg) => {
          setProfile(approvedProfile);
          setConfig(updatedCfg);
          setView("readiness");
        }}
        onBack={() => setView("start")}
      />
    );
  } else if (view === "readiness") {
    content = (
      <ReadinessPage
        config={config}
        profile={profile}
        onSessionStarted={(newSession) => {
          localStorage.setItem("aic_active_session_id", newSession.id);
          setSession(newSession);
          setView("interview");
        }}
        onBackToConfig={() => setView("start")}
      />
    );
  } else if (view === "interview" && session) {
    content = (
      <InterviewPage
        session={session}
        onSession={setSession}
        onFinished={(finished) => {
          localStorage.setItem("aic_active_session_id", finished.id);
          setSession(finished);
          setView("done");
        }}
      />
    );
  } else if (view === "history") {
    content = (
      <HistoryPage
        onViewSession={(sess) => {
          localStorage.setItem("aic_active_session_id", sess.id);
          setSession(sess);
          if (
            sess.status === "in_progress" ||
            sess.status === "created" ||
            sess.status === "paused"
          ) {
            setView("interview");
          } else {
            setView("done");
          }
        }}
      />
    );
  } else if (view === "competency") {
    content = <CompetencyPage />;
  } else {
    content = (
      <DonePage
        session={session!}
        onRestart={() => {
          localStorage.removeItem("aic_active_session_id");
          setSession(null);
          setProfile(null);
          setView("start");
        }}
      />
    );
  }

  return (
    <div className="min-h-screen bg-slate-50 flex flex-col text-slate-900 font-sans">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:absolute focus:top-2 focus:left-2 focus:z-50 focus:bg-indigo-600 focus:text-white focus:rounded-md focus:shadow-md text-sm font-medium"
      >
        Skip to main content
      </a>
      <header className="bg-white border-b border-slate-200 px-4 sm:px-6 py-3.5 flex flex-wrap justify-between items-center gap-3 shadow-xs">
        <button
          type="button"
          onClick={() => setView("start")}
          className="flex items-center gap-2.5 text-left rounded-lg p-1 -m-1 focus-visible:ring-2 focus-visible:ring-indigo-600"
          aria-label="AI Interview Coach Home"
        >
          <svg className="h-6 w-6 text-indigo-600" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M21 15a2 2 0 0 1-2 2H8l-5 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
          </svg>
          <span className="font-bold text-lg tracking-tight text-slate-900">
            AI Interview Coach
          </span>
        </button>

        <nav aria-label="Main Navigation" className="flex items-center gap-2 sm:gap-6 text-sm font-medium order-3 md:order-2 w-full md:w-auto justify-center md:justify-start border-t md:border-t-0 pt-2 md:pt-0 border-slate-100">
          <button
            type="button"
            onClick={() => setView("start")}
            aria-current={view === "start" || view === "readiness" || view === "profile" ? "page" : undefined}
            className={`px-2.5 py-1.5 rounded-md transition ${
              view === "start" || view === "readiness" || view === "profile"
                ? "text-indigo-600 font-semibold bg-indigo-50/60"
                : "text-slate-600 hover:text-slate-900 hover:bg-slate-100"
            }`}
          >
            New Session
          </button>
          <button
            type="button"
            onClick={() => setView("history")}
            aria-current={view === "history" ? "page" : undefined}
            className={`px-2.5 py-1.5 rounded-md transition ${
              view === "history"
                ? "text-indigo-600 font-semibold bg-indigo-50/60"
                : "text-slate-600 hover:text-slate-900 hover:bg-slate-100"
            }`}
          >
            History
          </button>
          <button
            type="button"
            onClick={() => setView("competency")}
            aria-current={view === "competency" ? "page" : undefined}
            className={`px-2.5 py-1.5 rounded-md transition ${
              view === "competency"
                ? "text-indigo-600 font-semibold bg-indigo-50/60"
                : "text-slate-600 hover:text-slate-900 hover:bg-slate-100"
            }`}
          >
            Competency Trends
          </button>
        </nav>

        <div className="flex items-center gap-3 text-sm text-slate-600 order-2 md:order-3">
          <span className="hidden sm:inline-block font-medium truncate max-w-[160px]">{user.email}</span>
          <button
            type="button"
            onClick={handleLogout}
            className="text-slate-500 hover:text-slate-900 underline text-xs p-1 rounded focus-visible:ring-2 focus-visible:ring-indigo-600"
          >
            Logout
          </button>
        </div>
      </header>
      <main id="main-content" tabIndex={-1} className="flex-1 focus:outline-none">
        {content}
      </main>
    </div>
  );
}
