// Mirrors app/schemas/session.py. Phase 8 replaces this with types generated from
// /openapi.json; until then, any change here must have a matching backend change.

export type Role = "pm" | "ai_pm";
export type Mode = "standard" | "product_sense" | "metrics" | "behavioral";
export type InterviewDepth = "short" | "medium" | "complete" | "expert";
export type InterviewDifficulty = "beginner" | "standard" | "hard" | "expert";
export type InterviewModality = "voice" | "text";
export type TurnType = "main" | "follow_up" | "pushback" | "clue_reveal" | "system";

export interface InterviewConfig {
  role: Role;
  mode: Mode;
  depth: InterviewDepth;
  difficulty: InterviewDifficulty;
  modality: InterviewModality;
  targetTurns?: number;
  profileId?: string | null;
  jdText?: string | null;
}

export interface Turn {
  id: string;
  index: number;
  turn_type: TurnType;
  question_text: string;
  answer_text: string | null;
  asked_at: string;
  answered_at: string | null;
}

export interface SessionOut {
  id: string;
  role: Role;
  mode: Mode;
  status: string;
  target_turns: number;
  answered_count: number;
  current_index: number;
  model_name: string;
  created_at: string;
  started_at?: string | null;
  ended_at: string | null;
  turns: Turn[];
  revealed_findings: string[];
  depth?: string;
  difficulty_label?: string;
  modality?: string;
  target_duration_minutes?: number;
  max_turns?: number;
  status_message?: string;
  total_turns_completed?: number;
  termination_reason?: string | null;
}

export interface SubmitAnswerResponse {
  session: SessionOut;
  next_turn: Turn | null;
  finished: boolean;
}

export interface LlmHealth {
  ok: boolean;
  reachable: boolean;
  model: string;
  model_present?: boolean;
  latency_ms?: number;
  hint?: string | null;
  error?: string;
}

export interface ApiError {
  code: string;
  message: string;
}

export interface EvidenceItem {
  quote: string;
  turn_id?: string | null;
  verified: boolean;
  match_ratio?: number | null;
}

export interface DimensionResult {
  dimension: string;
  score: number | null;
  confidence: "high" | "medium" | "low";
  abstained: boolean;
  rationale: string;
  evidence: EvidenceItem[];
}

export interface GuardrailFlagOut {
  type: string;
  severity: string;
  message: string;
  advice: string;
}

export interface EvaluationReportResponse {
  status: string;
  progress: number;
  results: DimensionResult[];
  guardrails: GuardrailFlagOut[];
  overall_summary?: string | null;
  composite_score?: number | null;
}
export interface ProfileMetric {
  name: string;
  delta?: string | null;
}
export interface ResumeEvidence {
  id: string;
  claim: string;
  kind: string;
  period?: string | null;
  metrics: ProfileMetric[];
}
export interface StructuredProfile {
  role_target?: string | null;
  resume_evidence: ResumeEvidence[];
  jd_emphasis: string[];
  skills: string[];
  notes?: string | null;
}
export interface ProfileResponse {
  id: string;
  user_id: string;
  structured_profile: StructuredProfile;
  is_approved: boolean;
  version: number;
}

export interface SessionHistoryItem {
  id: string;
  role: string;
  mode: string;
  status: string;
  evaluation_status: string | null;
  target_turns: number;
  answered_count: number;
  started_at: string | null;
  ended_at: string | null;
}

export interface SessionHistoryResponse {
  items: SessionHistoryItem[];
}

export interface CompetencyTrendData {
  session_id: string;
  date: string;
  score: number;
  ewma: number;
}

export interface CompetencySeries {
  competency: string;
  data: CompetencyTrendData[];
}

export interface CompetencyResponse {
  role: string;
  series: CompetencySeries[];
}

export interface FeedbackCreate {
  rating: number;
  harder_than_chatgpt: boolean | null;
  free_text: string;
}

export interface FeedbackResponse {
  id: string;
  session_id: string;
  user_id: string;
  rating: number;
  harder_than_chatgpt: boolean | null;
  free_text: string;
  created_at: string;
}

// V2 SSE Event Types (Phase 3.0.4)
export type SSEEventType =
  | "turn.started"
  | "turn.completed"
  | "status"
  | "question.generating"
  | "question.validating"
  | "question.complete"
  | "question.fallback"
  | "termination.warning"
  | "termination.final"
  | "error"
  | "heartbeat";

export interface SSEBaseEvent {
  event: SSEEventType;
  session_id: string;
  sequence: number;
  timestamp: string;
}

export interface SSEStatusEvent extends SSEBaseEvent {
  event: "status";
  status: string;
  message?: string;
  progress?: number;
}

export interface SSEQuestionGeneratingEvent extends SSEBaseEvent {
  event: "question.generating";
  turn_index: number;
}

export interface SSEQuestionCompleteEvent extends SSEBaseEvent {
  event: "question.complete";
  turn_index: number;
  question_text: string;
}

export interface SSEQuestionFallbackEvent extends SSEBaseEvent {
  event: "question.fallback";
  turn_index: number;
  question_text: string;
  fallback_reason: string;
}

export interface SSETurnCompletedEvent extends SSEBaseEvent {
  event: "turn.completed";
  turn_index: number;
  turn_type: string;
  question_text: string;
  answer_text: string;
}

export interface SSETerminationWarningEvent extends SSEBaseEvent {
  event: "termination.warning";
  reason: string;
  estimated_turns_remaining: number;
  message: string;
}

export interface SSETerminationFinalEvent extends SSEBaseEvent {
  event: "termination.final";
  reason: string;
  final_turn_index: number;
  total_turns: number;
  termination_summary: string;
}

export interface SSEErrorEvent extends SSEBaseEvent {
  event: "error";
  error_code: string;
  message: string;
  recoverable: boolean;
}

export interface SSEHeartbeatEvent extends SSEBaseEvent {
  event: "heartbeat";
  session_status: string;
}

export type SSEEvent =
  | SSEStatusEvent
  | SSEQuestionGeneratingEvent
  | SSEQuestionCompleteEvent
  | SSEQuestionFallbackEvent
  | SSETurnCompletedEvent
  | SSETerminationWarningEvent
  | SSETerminationFinalEvent
  | SSEErrorEvent
  | SSEHeartbeatEvent
  | SSEBaseEvent;

// V2 API Response Types
export interface V2SessionResponse {
  id: string;
  status: string;
  mode: string;
  role: string;
  depth: string;
  difficulty_label: string;
  modality: string;
  target_duration_minutes: number;
  current_turn_index: number;
  total_turns_completed: number;
  max_turns: number;
  status_message: string;
  created_at: string;
  started_at: string | null;
  ended_at: string | null;
  termination_reason?: string | null;
  turns?: Turn[];
}

export interface V2CreateInterviewRequest {
  role?: string;
  mode?: string;
  depth?: InterviewDepth;
  starting_difficulty?: InterviewDifficulty;
  modality?: InterviewModality;
  profile_id?: string | null;
  jd_text?: string | null;
}

export interface V2PauseSessionRequest {
  reason?: string | null;
}

export interface V2PauseSessionResponse {
  session: V2SessionResponse;
  paused_at: string;
  status_message: string;
}

export interface V2ResumeSessionRequest {}

export interface V2ResumeSessionResponse {
  session: V2SessionResponse;
  resumed_at: string;
  status_message: string;
}

export interface V2EndSessionRequest {
  reason?: string | null;
}

export interface V2EndSessionResponse {
  session: V2SessionResponse;
  ended_at: string;
  termination_reason: string;
  status_message: string;
}

export interface V2TurnResponse {
  turn_accepted: boolean;
  client_turn_id: string | null;
  turn_index: number;
  session: V2SessionResponse;
  next_question: string | null;
  next_question_id: string | null;
  next_turn_type: string | null;
  is_finished: boolean;
  termination_reason: string | null;
  status_message: string;
}

// V2 Voice API Types (Phase 7)
export interface V2PTTStartRequest {
  session_id: string;
}

export interface V2PTTStartResponse {
  ready: boolean;
  session_id: string;
  turn_index: number;
  stt_language: string;
  max_audio_duration_seconds: number;
  status_message: string;
}

export interface V2AudioTurnRequest {
  session_id: string;
  audio_data: string | null;
  audio_file_ref: string | null;
  mime_type: string;
  language: string;
  client_turn_id: string | null;
}

export interface V2AudioTurnResponse {
  turn_accepted: boolean;
  transcript_text: string;
  turn_index: number;
  session: V2SessionResponse;
  next_question: string | null;
  next_question_audio_b64?: string | null;
  next_question_audio_mime?: string | null;
  is_finished: boolean;
  status_message: string;
}


