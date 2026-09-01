import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { api } from "../api/client";
import type { InterviewConfig, ProfileResponse, StructuredProfile } from "../types/api";

export function ProfilePage({
  profile,
  config,
  onApproved,
  onBack,
}: {
  profile: ProfileResponse;
  config: InterviewConfig;
  onApproved: (profile: ProfileResponse, config: InterviewConfig) => void;
  onBack: () => void;
}) {
  const [editedProfile, setEditedProfile] = useState<StructuredProfile>(profile.structured_profile);
  const [isExplicitlyConfirmed, setIsExplicitlyConfirmed] = useState(false);
  const [newSkill, setNewSkill] = useState("");
  const [newJdTag, setNewJdTag] = useState("");

  const updateDraft = useMutation({
    mutationFn: () => api.updateProfile(profile.id, editedProfile),
  });

  const approveAndContinue = useMutation({
    mutationFn: async () => {
      // Persist whatever the candidate edited on this page BEFORE approving
      await api.updateProfile(profile.id, editedProfile);
      const approved = await api.approveProfile(profile.id);
      return approved;
    },
    onSuccess: (approvedProfile) => {
      onApproved(approvedProfile, {
        ...config,
        profileId: approvedProfile.id,
      });
    },
  });

  const handleAddSkill = () => {
    if (!newSkill.trim()) return;
    const currentSkills = editedProfile.skills || [];
    if (!currentSkills.includes(newSkill.trim())) {
      setEditedProfile({
        ...editedProfile,
        skills: [...currentSkills, newSkill.trim()],
      });
    }
    setNewSkill("");
  };

  const handleAddJdTag = () => {
    if (!newJdTag.trim()) return;
    const currentJd = editedProfile.jd_emphasis || [];
    if (!currentJd.includes(newJdTag.trim())) {
      setEditedProfile({
        ...editedProfile,
        jd_emphasis: [...currentJd, newJdTag.trim()],
      });
    }
    setNewJdTag("");
  };

  return (
    <div className="mx-auto max-w-3xl space-y-8 p-6 md:p-8">
      <header>
        <button
          type="button"
          onClick={onBack}
          className="text-sm font-medium text-slate-500 hover:text-slate-800 mb-4 inline-flex items-center gap-1"
        >
          <span>&larr;</span> Back to Setup
        </button>
        <h1 className="text-3xl font-semibold tracking-tight text-slate-900">
          Review Candidate Profile
        </h1>
        <div className="mt-3 rounded-lg border border-indigo-200 bg-indigo-50/80 p-4 text-sm text-indigo-950">
          <p className="font-medium">Deliberate calibration review (PRD §6)</p>
          <p className="mt-1 text-indigo-900">
            This structured profile grounds your interview. Verify or edit any claims, metrics, and
            time periods below so the interviewer probes your actual background accurately.
          </p>
        </div>
      </header>

      <section className="space-y-6">
        {/* Target Role */}
        <div className="space-y-1">
          <label htmlFor="target-role" className="text-sm font-semibold uppercase tracking-wide text-slate-500">
            Target Role Target
          </label>
          <input
            id="target-role"
            type="text"
            className="w-full mt-1 p-2.5 border border-slate-300 rounded-lg text-sm bg-white focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 focus-visible:ring-2 focus-visible:ring-indigo-600"
            value={editedProfile.role_target || ""}
            onChange={(e) => setEditedProfile({ ...editedProfile, role_target: e.target.value })}
            placeholder="e.g. Associate Product Manager, AI PM"
          />
        </div>

        {/* Resume Evidence */}
        <div className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-500">
              Extracted Resume Evidence
            </h2>
            <span className="text-xs text-slate-400">
              {editedProfile.resume_evidence.length} claims extracted
            </span>
          </div>

          <div className="space-y-3">
            {editedProfile.resume_evidence.map((ev, i) => (
              <div key={ev.id || i} className="border border-slate-200 bg-white p-4 rounded-lg space-y-3 shadow-xs">
                <div>
                  <label htmlFor={`claim-${i}`} className="block text-xs font-semibold text-slate-600 mb-1">
                    Claim / Achievement
                  </label>
                  <input
                    id={`claim-${i}`}
                    type="text"
                    aria-label={`Claim ${i + 1}`}
                    className="w-full font-medium p-2 border border-slate-300 rounded text-sm text-slate-900 focus:border-indigo-500 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-600"
                    value={ev.claim}
                    onChange={(e) => {
                      const newEv = [...editedProfile.resume_evidence];
                      newEv[i].claim = e.target.value;
                      setEditedProfile({ ...editedProfile, resume_evidence: newEv });
                    }}
                  />
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  <div>
                    <label htmlFor={`kind-${i}`} className="block text-xs text-slate-500 mb-1">Kind</label>
                    <input
                      id={`kind-${i}`}
                      type="text"
                      aria-label={`Claim kind ${i + 1}`}
                      className="w-full p-1.5 border border-slate-300 rounded text-xs text-slate-700 focus-visible:ring-2 focus-visible:ring-indigo-600"
                      placeholder="e.g. project, experience, internship"
                      value={ev.kind}
                      onChange={(e) => {
                        const newEv = [...editedProfile.resume_evidence];
                        newEv[i].kind = e.target.value;
                        setEditedProfile({ ...editedProfile, resume_evidence: newEv });
                      }}
                    />
                  </div>
                  <div>
                    <label htmlFor={`period-${i}`} className="block text-xs text-slate-500 mb-1">Period / Date</label>
                    <input
                      id={`period-${i}`}
                      type="text"
                      aria-label={`Claim period ${i + 1}`}
                      className="w-full p-1.5 border border-slate-300 rounded text-xs text-slate-700 focus-visible:ring-2 focus-visible:ring-indigo-600"
                      placeholder="e.g. 2024, Summer 2023"
                      value={ev.period || ""}
                      onChange={(e) => {
                        const newEv = [...editedProfile.resume_evidence];
                        newEv[i].period = e.target.value;
                        setEditedProfile({ ...editedProfile, resume_evidence: newEv });
                      }}
                    />
                  </div>
                </div>

                <div className="space-y-1">
                  <div className="text-xs font-semibold text-slate-600">Attached Metrics:</div>
                  <div className="flex flex-wrap gap-1.5">
                    {ev.metrics && ev.metrics.length > 0 ? (
                      ev.metrics.map((m, j) => (
                        <span key={j} className="bg-slate-100 border border-slate-200 px-2 py-0.5 rounded text-xs text-slate-700">
                          {m.name} {m.delta && <strong className="text-indigo-600 font-semibold">({m.delta})</strong>}
                        </span>
                      ))
                    ) : (
                      <span className="text-xs text-slate-400 italic">No specific metric attached</span>
                    )}
                  </div>
                </div>

                <div className="flex justify-end pt-1">
                  <button
                    type="button"
                    className="text-red-600 text-xs font-medium hover:underline p-1.5 rounded focus-visible:ring-2 focus-visible:ring-red-600"
                    aria-label={`Remove claim: ${ev.claim}`}
                    onClick={() => {
                      const newEv = [...editedProfile.resume_evidence];
                      newEv.splice(i, 1);
                      setEditedProfile({ ...editedProfile, resume_evidence: newEv });
                    }}
                  >
                    Remove Claim
                  </button>
                </div>
              </div>
            ))}

            <button
              type="button"
              className="text-indigo-600 font-medium text-sm hover:underline inline-flex items-center gap-1 p-2 rounded focus-visible:ring-2 focus-visible:ring-indigo-600 min-h-[44px]"
              onClick={() => {
                setEditedProfile({
                  ...editedProfile,
                  resume_evidence: [
                    ...editedProfile.resume_evidence,
                    { id: `re_${Date.now()}`, claim: "New Claim / Project", kind: "project", metrics: [] },
                  ],
                });
              }}
            >
              + Add Custom Evidence Item
            </button>
          </div>
        </div>

        {/* JD Emphasis */}
        <div className="space-y-2">
          <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-500">
            Job Description Emphasis Areas
          </h2>
          <div className="flex flex-wrap gap-2 items-center" role="list" aria-label="Job description emphasis tags">
            {editedProfile.jd_emphasis.map((jd, i) => (
              <div
                key={i}
                role="listitem"
                className="bg-indigo-50 border border-indigo-200 text-indigo-900 px-3 py-1 rounded-full text-xs font-medium flex items-center gap-2"
              >
                <span>{jd}</span>
                <button
                  type="button"
                  className="text-indigo-400 hover:text-indigo-700 p-0.5 rounded focus-visible:ring-2 focus-visible:ring-indigo-600"
                  onClick={() => {
                    const newJd = [...editedProfile.jd_emphasis];
                    newJd.splice(i, 1);
                    setEditedProfile({ ...editedProfile, jd_emphasis: newJd });
                  }}
                  aria-label={`Remove emphasis: ${jd}`}
                >
                  &times;
                </button>
              </div>
            ))}
          </div>
          <div className="flex gap-2 pt-1 max-w-sm">
            <label htmlFor="new-jd-tag" className="sr-only">Add job description emphasis tag</label>
            <input
              id="new-jd-tag"
              type="text"
              value={newJdTag}
              onChange={(e) => setNewJdTag(e.target.value)}
              placeholder="Add emphasis (e.g. Growth, AI evals)"
              className="flex-1 p-1.5 text-xs border border-slate-300 rounded focus-visible:ring-2 focus-visible:ring-indigo-600"
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  handleAddJdTag();
                }
              }}
            />
            <button
              type="button"
              onClick={handleAddJdTag}
              className="px-3 py-1.5 text-xs bg-slate-200 hover:bg-slate-300 text-slate-800 rounded font-medium focus-visible:ring-2 focus-visible:ring-indigo-600 min-h-[36px]"
            >
              Add
            </button>
          </div>
        </div>

        {/* Skills */}
        <div className="space-y-2">
          <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-500">
            Skills & Competencies
          </h2>
          <div className="flex flex-wrap gap-2 items-center" role="list" aria-label="Skills and competencies tags">
            {(editedProfile.skills || []).map((skill, i) => (
              <div
                key={i}
                role="listitem"
                className="bg-slate-100 border border-slate-200 text-slate-800 px-3 py-1 rounded-full text-xs font-medium flex items-center gap-2"
              >
                <span>{skill}</span>
                <button
                  type="button"
                  className="text-slate-400 hover:text-slate-700 p-0.5 rounded focus-visible:ring-2 focus-visible:ring-indigo-600"
                  onClick={() => {
                    const newSkills = [...(editedProfile.skills || [])];
                    newSkills.splice(i, 1);
                    setEditedProfile({ ...editedProfile, skills: newSkills });
                  }}
                  aria-label={`Remove skill: ${skill}`}
                >
                  &times;
                </button>
              </div>
            ))}
          </div>
          <div className="flex gap-2 pt-1 max-w-sm">
            <label htmlFor="new-skill-tag" className="sr-only">Add skill tag</label>
            <input
              id="new-skill-tag"
              type="text"
              value={newSkill}
              onChange={(e) => setNewSkill(e.target.value)}
              placeholder="Add skill (e.g. SQL, A/B Testing)"
              className="flex-1 p-1.5 text-xs border border-slate-300 rounded focus-visible:ring-2 focus-visible:ring-indigo-600"
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  handleAddSkill();
                }
              }}
            />
            <button
              type="button"
              onClick={handleAddSkill}
              className="px-3 py-1.5 text-xs bg-slate-200 hover:bg-slate-300 text-slate-800 rounded font-medium focus-visible:ring-2 focus-visible:ring-indigo-600 min-h-[36px]"
            >
              Add
            </button>
          </div>
        </div>
      </section>

      {/* Explicit Approval Checkbox & Actions */}
      <section className="space-y-4 border-t border-slate-200 pt-6">
        <label htmlFor="confirm-profile-checkbox" className="flex items-start gap-3 p-4 rounded-lg border border-indigo-200 bg-indigo-50/50 cursor-pointer">
          <input
            id="confirm-profile-checkbox"
            type="checkbox"
            checked={isExplicitlyConfirmed}
            onChange={(e) => setIsExplicitlyConfirmed(e.target.checked)}
            aria-describedby="profile-confirm-desc"
            className="mt-1 h-4 w-4 rounded border-slate-300 text-indigo-600 focus:ring-indigo-500 accent-indigo-600 focus-visible:ring-2 focus-visible:ring-indigo-600"
          />
          <div className="text-sm">
            <span className="font-semibold text-slate-900">
              I confirm and approve this profile snapshot
            </span>
            <p id="profile-confirm-desc" className="text-xs text-slate-600 mt-0.5">
              I verify that the claims, metrics, and background details above represent the context for my interview.
            </p>
          </div>
        </label>

        <div className="flex flex-col sm:flex-row gap-3">
          <button
            type="button"
            onClick={() => updateDraft.mutate()}
            disabled={updateDraft.isPending}
            className="rounded-lg border border-slate-300 bg-white px-5 py-3 text-sm font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-60 min-h-[44px] focus-visible:ring-2 focus-visible:ring-indigo-600"
          >
            {updateDraft.isPending ? "Saving Draft..." : "Save Draft"}
          </button>
          <button
            type="button"
            onClick={() => approveAndContinue.mutate()}
            disabled={!isExplicitlyConfirmed || approveAndContinue.isPending || updateDraft.isPending}
            className="flex-1 rounded-lg bg-indigo-600 px-5 py-3 text-sm font-semibold text-white transition hover:bg-indigo-700 disabled:opacity-50 shadow-sm min-h-[44px] focus-visible:ring-2 focus-visible:ring-indigo-600 focus-visible:ring-offset-2"
          >
            {approveAndContinue.isPending ? "Approving Profile..." : "Explicitly Approve & Continue to Readiness"}
          </button>
        </div>

        {updateDraft.isError && (
          <p role="alert" className="text-sm text-red-600">{(updateDraft.error as Error).message}</p>
        )}
        {approveAndContinue.isError && (
          <p role="alert" className="text-sm text-red-600">{(approveAndContinue.error as Error).message}</p>
        )}
      </section>
    </div>
  );
}
