import {
  AlertCircle,
  Check,
  ClipboardCheck,
  Edit3,
  Loader2,
  X,
  XCircle,
} from 'lucide-react';
import { useEffect, useState } from 'react';
import type {
  ApprovalAction,
  ApprovalRequest,
  SearchPlanApprovalInterruptPayload,
  SearchPlanReview as SearchPlanReviewData,
} from '../../types/api';

interface SearchPlanReviewProps {
  interrupt: SearchPlanApprovalInterruptPayload;
  planReview: SearchPlanReviewData | null;
  approvalFeedback: string | null;
  isSubmitting: boolean;
  activeAction: ApprovalAction | null;
  apiError: string | null;
  onSubmitApproval: (payload: ApprovalRequest) => Promise<boolean>;
}

function splitCsv(value: string): string[] {
  return value
    .split(',')
    .map((item) => item.trim())
    .filter(Boolean);
}

export function SearchPlanReview({
  interrupt,
  planReview,
  approvalFeedback,
  isSubmitting,
  activeAction,
  apiError,
  onSubmitApproval,
}: SearchPlanReviewProps) {
  const review = planReview ?? interrupt.search_plan_review ?? {};
  const attempts = interrupt.approval_attempts ?? 0;

  const [isEditing, setIsEditing] = useState(false);
  const [confirmReject, setConfirmReject] = useState(false);
  const [rejectReason, setRejectReason] = useState('');
  const [editError, setEditError] = useState<string | null>(null);

  const [role, setRole] = useState(review.target_role ?? '');
  const [location, setLocation] = useState(review.location ?? '');
  const [country, setCountry] = useState(review.country ?? '');
  const [seniority, setSeniority] = useState(review.seniority ?? '');
  const [workMode, setWorkMode] = useState(review.work_mode ?? '');
  const [maxResults, setMaxResults] = useState(
    String(review.maximum_results ?? 20)
  );
  const [keywordsCsv, setKeywordsCsv] = useState(
    (review.search_keywords ?? []).join(', ')
  );
  const [providersCsv, setProvidersCsv] = useState(
    (review.selected_providers ?? []).join(', ')
  );
  const [expansionStrategy, setExpansionStrategy] = useState(
    review.planned_expansion_strategy ?? ''
  );
  const [modifyNote, setModifyNote] = useState('');

  useEffect(() => {
    setRole(review.target_role ?? '');
    setLocation(review.location ?? '');
    setCountry(review.country ?? '');
    setSeniority(review.seniority ?? '');
    setWorkMode(review.work_mode ?? '');
    setMaxResults(String(review.maximum_results ?? 20));
    setKeywordsCsv((review.search_keywords ?? []).join(', '));
    setProvidersCsv((review.selected_providers ?? []).join(', '));
    setExpansionStrategy(review.planned_expansion_strategy ?? '');
    setEditError(null);
  }, [
    review.target_role,
    review.location,
    review.country,
    review.seniority,
    review.work_mode,
    review.maximum_results,
    (review.search_keywords ?? []).join(','),
    (review.selected_providers ?? []).join(','),
    review.planned_expansion_strategy,
  ]);

  const handleModifySubmit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (isSubmitting) return;

    const trimmedRole = role.trim();
    const trimmedLoc = location.trim();
    const parsedMax = Number.parseInt(maxResults, 10);

    if (!trimmedRole) {
      setEditError('Target role cannot be empty.');
      return;
    }
    if (!trimmedLoc) {
      setEditError('Target location cannot be empty.');
      return;
    }
    if (!Number.isFinite(parsedMax) || parsedMax < 1 || parsedMax > 200) {
      setEditError('Maximum results must be a whole number between 1 and 200.');
      return;
    }

    setEditError(null);
    const modifications: Record<string, unknown> = {
      original_role: trimmedRole,
      original_location: trimmedLoc,
      country: country.trim() || null,
      seniority: seniority.trim() || null,
      work_mode: workMode.trim() || null,
      target_posting_count: parsedMax,
      search_queries: splitCsv(keywordsCsv),
      selected_providers: splitCsv(providersCsv),
      expansion_strategy: expansionStrategy.trim(),
    };

    const ok = await onSubmitApproval({
      action: 'modify',
      modifications,
      feedback: modifyNote.trim() || undefined,
    });
    if (ok) {
      setIsEditing(false);
      setModifyNote('');
    }
  };

  const handleRejectConfirm = async () => {
    if (isSubmitting) return;
    await onSubmitApproval({
      action: 'reject',
      feedback: rejectReason.trim() || 'Rejected by user during plan review.',
    });
  };

  const metadataFields: Array<{ label: string; value: string }> = [];
  if (review.target_role) metadataFields.push({ label: 'Role', value: review.target_role });
  if (review.location) metadataFields.push({ label: 'Location', value: review.location });
  if (review.country) metadataFields.push({ label: 'Country', value: review.country });
  if (review.seniority) metadataFields.push({ label: 'Seniority', value: review.seniority });
  if (review.work_mode) metadataFields.push({ label: 'Work Mode', value: review.work_mode });
  if (review.currency) metadataFields.push({ label: 'Currency', value: review.currency });
  if (review.maximum_results !== undefined && review.maximum_results !== null) {
    metadataFields.push({
      label: 'Maximum Result Limit',
      value: String(review.maximum_results),
    });
  }
  if (review.search_filters?.job_type) {
    metadataFields.push({ label: 'Job Type Filter', value: review.search_filters.job_type });
  }
  if (review.search_filters?.date_range) {
    metadataFields.push({ label: 'Date Range Filter', value: review.search_filters.date_range });
  }

  return (
    <section className="rounded-xl border border-indigo-200 bg-indigo-50/50 p-6 shadow-2xs">
      {/* Header */}
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-start">
        <div className="flex items-start gap-3">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-indigo-100 text-indigo-700">
            <ClipboardCheck className="h-5 w-5" />
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-base font-semibold text-indigo-950">
                Search Plan Approval Required
              </h3>
              {attempts > 0 && (
                <span className="rounded-full border border-indigo-200 bg-white px-2.5 py-0.5 text-[11px] font-medium text-indigo-700">
                  Revision {attempts}
                </span>
              )}
            </div>
            <p className="mt-0.5 text-xs text-indigo-900/90">
              Review the generated search plan below. No job provider APIs are
              called until you explicitly approve.
            </p>
          </div>
        </div>

        <button
          type="button"
          disabled={isSubmitting}
          onClick={() => {
            setIsEditing((prev) => !prev);
            setConfirmReject(false);
          }}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-indigo-200 bg-white px-3 py-1.5 text-xs font-medium text-indigo-700 hover:bg-indigo-50 disabled:opacity-50"
        >
          <Edit3 className="h-3.5 w-3.5" />
          <span>{isEditing ? 'Cancel Edit' : 'Modify Plan'}</span>
        </button>
      </div>

      {/* Feedback / Validation Notices */}
      {(interrupt.validation_error || apiError || approvalFeedback) && (
        <div
          role="alert"
          className={`mt-4 flex items-start gap-2.5 rounded-lg border px-3.5 py-3 text-xs ${
            interrupt.validation_error || apiError
              ? 'border-rose-200 bg-rose-50 text-rose-800'
              : 'border-indigo-200 bg-white text-indigo-900'
          }`}
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>
            {apiError ?? interrupt.validation_error ?? approvalFeedback}
          </span>
        </div>
      )}

      {/* Read-only Plan Cards OR Edit Form */}
      {!isEditing ? (
        <div className="mt-5 space-y-4">
          {metadataFields.length > 0 && (
            <dl className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {metadataFields.map((field) => (
                <div
                  key={field.label}
                  className="rounded-lg border border-indigo-100 bg-white p-3.5 shadow-2xs"
                >
                  <dt className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
                    {field.label}
                  </dt>
                  <dd className="mt-1 text-sm font-medium text-slate-900">
                    {field.value}
                  </dd>
                </div>
              ))}
            </dl>
          )}

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {/* Keywords & Variations */}
            <div className="rounded-lg border border-indigo-100 bg-white p-4 shadow-2xs">
              <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Search Keywords & Variations
              </h4>
              {review.search_keywords && review.search_keywords.length > 0 && (
                <div className="mt-2.5 flex flex-wrap gap-1.5">
                  {review.search_keywords.map((kw) => (
                    <span
                      key={kw}
                      className="rounded-md border border-indigo-200 bg-indigo-50 px-2 py-0.5 text-xs font-medium text-indigo-800"
                    >
                      {kw}
                    </span>
                  ))}
                </div>
              )}
              {review.title_variations && review.title_variations.length > 0 && (
                <p className="mt-2.5 text-xs text-slate-600">
                  <span className="font-medium text-slate-700">Titles: </span>
                  {review.title_variations.join(', ')}
                </p>
              )}
              {review.location_variations &&
                review.location_variations.length > 0 && (
                  <p className="mt-1 text-xs text-slate-600">
                    <span className="font-medium text-slate-700">
                      Locations:{' '}
                    </span>
                    {review.location_variations.join(', ')}
                  </p>
                )}
            </div>

            {/* Providers & Strategy */}
            <div className="rounded-lg border border-indigo-100 bg-white p-4 shadow-2xs">
              <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                Providers & Expansion Strategy
              </h4>
              {review.selected_providers &&
              review.selected_providers.length > 0 ? (
                <div className="mt-2.5 flex flex-wrap gap-1.5">
                  {review.selected_providers.map((prov) => (
                    <span
                      key={prov}
                      className="rounded-md border border-slate-200 bg-slate-100 px-2.5 py-0.5 font-mono text-xs font-medium text-slate-800"
                    >
                      {prov}
                    </span>
                  ))}
                </div>
              ) : (
                <p className="mt-2 text-xs text-slate-500">
                  Providers will be selected based on target geography.
                </p>
              )}
              {review.planned_expansion_strategy && (
                <p className="mt-3 text-xs leading-relaxed text-slate-600">
                  <span className="font-medium text-slate-700">Strategy: </span>
                  {review.planned_expansion_strategy}
                </p>
              )}
            </div>
          </div>
        </div>
      ) : (
        <form
          onSubmit={(e) => void handleModifySubmit(e)}
          className="mt-5 space-y-4 rounded-lg border border-indigo-200 bg-white p-4 shadow-2xs"
        >
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            <div>
              <label className="block text-xs font-medium text-slate-700">
                Role <span className="text-rose-600">*</span>
              </label>
              <input
                type="text"
                value={role}
                disabled={isSubmitting}
                onChange={(e) => setRole(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700">
                Location <span className="text-rose-600">*</span>
              </label>
              <input
                type="text"
                value={location}
                disabled={isSubmitting}
                onChange={(e) => setLocation(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700">
                Country
              </label>
              <input
                type="text"
                value={country}
                disabled={isSubmitting}
                placeholder="e.g., India"
                onChange={(e) => setCountry(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700">
                Seniority
              </label>
              <input
                type="text"
                value={seniority}
                disabled={isSubmitting}
                placeholder="e.g., Senior"
                onChange={(e) => setSeniority(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700">
                Work Mode
              </label>
              <input
                type="text"
                value={workMode}
                disabled={isSubmitting}
                placeholder="e.g., Remote, Hybrid, Onsite"
                onChange={(e) => setWorkMode(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700">
                Maximum Results (1–200)
              </label>
              <input
                type="number"
                min={1}
                max={200}
                value={maxResults}
                disabled={isSubmitting}
                onChange={(e) => setMaxResults(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm focus:border-indigo-500 focus:outline-none"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="block text-xs font-medium text-slate-700">
                Search Keywords (comma-separated)
              </label>
              <input
                type="text"
                value={keywordsCsv}
                disabled={isSubmitting}
                onChange={(e) => setKeywordsCsv(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700">
                Selected Providers (comma-separated)
              </label>
              <input
                type="text"
                value={providersCsv}
                disabled={isSubmitting}
                onChange={(e) => setProvidersCsv(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm focus:border-indigo-500 focus:outline-none"
              />
            </div>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700">
              Expansion Strategy
            </label>
            <textarea
              rows={2}
              value={expansionStrategy}
              disabled={isSubmitting}
              onChange={(e) => setExpansionStrategy(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700">
              Modification Note (optional)
            </label>
            <input
              type="text"
              value={modifyNote}
              disabled={isSubmitting}
              placeholder="Explain what you adjusted..."
              onChange={(e) => setModifyNote(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm focus:border-indigo-500 focus:outline-none"
            />
          </div>

          {editError && (
            <p className="text-xs font-medium text-rose-600">{editError}</p>
          )}

          <div className="flex justify-end gap-2 border-t border-slate-200 pt-3">
            <button
              type="button"
              disabled={isSubmitting}
              onClick={() => setIsEditing(false)}
              className="rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={isSubmitting}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-60"
            >
              {isSubmitting && activeAction === 'modify' ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  <span>Saving Changes...</span>
                </>
              ) : (
                <span>Save Modified Plan</span>
              )}
            </button>
          </div>
        </form>
      )}

      {/* Reject Confirmation Dialog */}
      {confirmReject && (
        <div
          role="dialog"
          aria-label="Confirm search plan rejection"
          className="mt-5 rounded-lg border border-rose-200 bg-rose-50 p-4"
        >
          <p className="text-xs font-semibold text-rose-900">
            Confirm Search Plan Rejection
          </p>
          <p className="mt-1 text-xs text-rose-800">
            Rejecting stops this research session cleanly. No job provider APIs
            will be called.
          </p>
          <input
            type="text"
            value={rejectReason}
            disabled={isSubmitting}
            onChange={(e) => setRejectReason(e.target.value)}
            placeholder="Optional rejection reason..."
            className="mt-3 w-full rounded-lg border border-rose-200 bg-white px-3 py-1.5 text-xs text-slate-900 focus:border-rose-400 focus:outline-none"
          />
          <div className="mt-3 flex justify-end gap-2">
            <button
              type="button"
              disabled={isSubmitting}
              onClick={() => setConfirmReject(false)}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <X className="h-3.5 w-3.5" />
              <span>Keep Plan</span>
            </button>
            <button
              type="button"
              disabled={isSubmitting}
              onClick={() => void handleRejectConfirm()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-rose-700 disabled:opacity-60"
            >
              {isSubmitting && activeAction === 'reject' ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  <span>Rejecting...</span>
                </>
              ) : (
                <>
                  <XCircle className="h-3.5 w-3.5" />
                  <span>Confirm Reject</span>
                </>
              )}
            </button>
          </div>
        </div>
      )}

      {/* Action Footer */}
      {!isEditing && !confirmReject && (
        <div className="mt-5 flex flex-col justify-between gap-3 border-t border-indigo-200/80 pt-4 sm:flex-row sm:items-center">
          <button
            type="button"
            disabled={isSubmitting}
            onClick={() => setConfirmReject(true)}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-rose-200 bg-white px-3.5 py-2 text-xs font-medium text-rose-700 hover:bg-rose-50 disabled:opacity-50"
          >
            <XCircle className="h-4 w-4" />
            <span>Reject Plan</span>
          </button>

          <button
            type="button"
            disabled={isSubmitting}
            onClick={() => void onSubmitApproval({ action: 'approve' })}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-medium text-white shadow-xs transition-colors hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {isSubmitting && activeAction === 'approve' ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>Executing Search & Analysis...</span>
              </>
            ) : (
              <>
                <Check className="h-4 w-4" />
                <span>Approve & Run Search</span>
              </>
            )}
          </button>
        </div>
      )}
    </section>
  );
}
