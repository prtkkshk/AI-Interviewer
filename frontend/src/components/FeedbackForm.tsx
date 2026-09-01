import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { FeedbackResponse } from "../types/api";

export function FeedbackForm({ sessionId }: { sessionId: string }) {
  const [rating, setRating] = useState<number>(0);
  const [harderThanChatgpt, setHarderThanChatgpt] = useState<boolean | null>(null);
  const [freeText, setFreeText] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [submitted, setSubmitted] = useState<FeedbackResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getFeedback(sessionId)
      .then((fb) => {
        if (fb) {
          setSubmitted(fb);
          setRating(fb.rating);
          setHarderThanChatgpt(fb.harder_than_chatgpt);
          setFreeText(fb.free_text);
        }
      })
      .catch(() => {
        // Not submitted yet — expected
      });
  }, [sessionId]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (rating < 1 || rating > 5) {
      setError("Please select a rating from 1 to 5.");
      return;
    }
    setError(null);
    setSubmitting(true);
    try {
      const res = await api.submitFeedback(sessionId, {
        rating,
        harder_than_chatgpt: harderThanChatgpt,
        free_text: freeText,
      });
      setSubmitted(res);
    } catch (err: any) {
      setError(err.message || "Failed to submit feedback. Please try again.");
    } finally {
      setSubmitting(false);
    }
  };

  if (submitted) {
    return (
      <div role="status" aria-live="polite" className="rounded-lg border border-emerald-200 bg-emerald-50 p-6 text-emerald-900">
        <div className="flex items-center gap-2 font-semibold">
          <svg className="h-5 w-5 text-emerald-600" fill="none" viewBox="0 0 24 24" stroke="currentColor" aria-hidden="true">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
          </svg>
          Feedback submitted!
        </div>
        <p className="mt-1 text-sm text-emerald-700">
          Thank you for helping us calibrate the interview coach.
        </p>
      </div>
    );
  }

  return (
    <form onSubmit={handleSubmit} className="rounded-lg border border-slate-200 bg-white p-6 space-y-5">
      <div>
        <h2 className="font-semibold text-slate-800">Beta Feedback</h2>
        <p className="text-xs text-slate-500 mt-0.5">
          Your feedback directly shapes our fresher calibration bar and scenario engine.
        </p>
      </div>

      {error && (
        <div role="alert" className="rounded-md bg-rose-50 p-3 text-sm text-rose-700">
          {error}
        </div>
      )}

      {/* 1-5 Rating */}
      <div>
        <span id="rating-group-label" className="block text-sm font-medium text-slate-700 mb-2">
          Overall Session Quality (1 = Poor, 5 = Excellent)
        </span>
        <div role="radiogroup" aria-labelledby="rating-group-label" className="flex gap-2">
          {[1, 2, 3, 4, 5].map((score) => (
            <button
              key={score}
              type="button"
              role="radio"
              aria-checked={rating === score}
              aria-label={`Rate ${score} out of 5`}
              onClick={() => setRating(score)}
              className={`h-11 w-11 rounded-lg border font-semibold text-sm transition-all focus-visible:ring-2 focus-visible:ring-indigo-600 ${
                rating === score
                  ? "border-indigo-600 bg-indigo-600 text-white shadow-sm"
                  : "border-slate-300 bg-white text-slate-700 hover:border-slate-400 hover:bg-slate-50"
              }`}
            >
              {score}
            </button>
          ))}
        </div>
      </div>

      {/* Pivotal question: Did this feel harder and more useful than ChatGPT? */}
      <div className="rounded-lg border border-indigo-100 bg-indigo-50/50 p-4">
        <span id="chatgpt-comparison-label" className="block text-sm font-semibold text-indigo-950 mb-1">
          Did this feel harder and more useful than ChatGPT?
        </span>
        <p className="text-xs text-indigo-800/80 mb-3">
          (The product differentiator: does friction and pushback make this better practice than a vanilla LLM?)
        </p>
        <div role="radiogroup" aria-labelledby="chatgpt-comparison-label" className="flex flex-col sm:flex-row gap-3">
          <button
            type="button"
            role="radio"
            aria-checked={harderThanChatgpt === true}
            onClick={() => setHarderThanChatgpt(true)}
            className={`flex-1 py-2.5 px-4 rounded-lg border text-sm font-medium transition-all min-h-[44px] focus-visible:ring-2 focus-visible:ring-indigo-600 ${
              harderThanChatgpt === true
                ? "border-indigo-600 bg-indigo-600 text-white shadow-sm"
                : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
            }`}
          >
            👍 Yes — harder & more useful
          </button>
          <button
            type="button"
            role="radio"
            aria-checked={harderThanChatgpt === false}
            onClick={() => setHarderThanChatgpt(false)}
            className={`flex-1 py-2.5 px-4 rounded-lg border text-sm font-medium transition-all min-h-[44px] focus-visible:ring-2 focus-visible:ring-indigo-600 ${
              harderThanChatgpt === false
                ? "border-indigo-600 bg-indigo-600 text-white shadow-sm"
                : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
            }`}
          >
            👎 No — not harder / not more useful
          </button>
        </div>
      </div>

      {/* Free text feedback */}
      <div>
        <label htmlFor="free-text-feedback" className="block text-sm font-medium text-slate-700 mb-1">
          Qualitative Feedback (optional)
        </label>
        <textarea
          id="free-text-feedback"
          rows={3}
          value={freeText}
          onChange={(e) => setFreeText(e.target.value)}
          placeholder="What felt realistic? What felt unfair or uncalibrated? Where did the interviewer push too hard or not enough?"
          className="w-full rounded-lg border border-slate-300 p-3 text-sm focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 focus-visible:ring-2 focus-visible:ring-indigo-600"
        />
      </div>

      <button
        type="submit"
        disabled={submitting}
        className="w-full sm:w-auto rounded-lg bg-indigo-600 px-6 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50 transition-colors min-h-[44px] focus-visible:ring-2 focus-visible:ring-indigo-600 focus-visible:ring-offset-2"
      >
        {submitting ? "Submitting..." : "Submit Feedback"}
      </button>
    </form>
  );
}
