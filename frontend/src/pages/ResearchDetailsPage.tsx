import {
  AlertCircle,
  ArrowLeft,
  CheckCircle2,
  Loader2,
  RefreshCw,
  XCircle,
} from 'lucide-react';
import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { apiClient, ApiError } from '../api/client';
import { ClarificationForm } from '../components/research/ClarificationForm';
import { ResearchProgressPanel } from '../components/research/ResearchProgressPanel';
import { SearchPlanReview } from '../components/research/SearchPlanReview';
import { StatusBadge } from '../components/ui/StatusBadge';
import type {
  ApprovalAction,
  ApprovalRequest,
  ClarificationInterruptPayload,
  MarketBriefReportResponse,
  ResearchStatusResponse,
  SearchPlanApprovalInterruptPayload,
  SearchPlanResponse,
} from '../types/api';
import {
  loadTrackedRuns,
  markRunUnconfirmed,
  upsertTrackedRun,
} from '../utils/storage';

const LazyMarketBriefDashboard = lazy(() =>
  import('../components/research/MarketBriefDashboard').then((m) => ({
    default: m.MarketBriefDashboard,
  }))
);

export function ResearchDetailsPage() {
  const { researchId } = useParams<{ researchId: string }>();
  const [session, setSession] = useState<ResearchStatusResponse | null>(null);
  const [planDetails, setPlanDetails] = useState<SearchPlanResponse | null>(null);
  const [report, setReport] = useState<MarketBriefReportResponse | null>(null);
  const [reportLoading, setReportLoading] = useState(false);
  const [reportError, setReportError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [clarifySubmitting, setClarifySubmitting] = useState(false);
  const [clarifyError, setClarifyError] = useState<string | null>(null);

  const [approvalSubmitting, setApprovalSubmitting] = useState(false);
  const [activeApprovalAction, setActiveApprovalAction] =
    useState<ApprovalAction | null>(null);
  const [approvalError, setApprovalError] = useState<string | null>(null);

  const [actionBanner, setActionBanner] = useState<string | null>(null);
  const [lastPolledAt, setLastPolledAt] = useState<string | null>(null);
  const [pollError, setPollError] = useState<string | null>(null);

  // Monotonic sequence & in-flight guards prevent stale/overlapping responses.
  const requestSeqRef = useRef(0);
  const inFlightPollRef = useRef(false);

  const trackedMeta = loadTrackedRuns().find(
    (item) => item.research_id === researchId
  );

  const fetchReport = useCallback(async (id: string) => {
    setReportLoading(true);
    setReportError(null);
    try {
      const reportData = await apiClient.getReport(id);
      setReport(reportData);
    } catch (err) {
      setReport(null);
      setReportError(
        err instanceof ApiError
          ? err.detail
          : 'Unable to load Market Brief report.'
      );
    } finally {
      setReportLoading(false);
    }
  }, []);

  const fetchStatus = useCallback(
    async ({ silent = false }: { silent?: boolean } = {}) => {
      if (!researchId) {
        setError('Missing research ID in URL.');
        setLoading(false);
        return;
      }
      if (silent && inFlightPollRef.current) {
        return;
      }

      const seq = ++requestSeqRef.current;
      if (silent) {
        inFlightPollRef.current = true;
      } else {
        setLoading(true);
        setError(null);
      }

      try {
        const data = await apiClient.getResearchStatus(researchId);
        if (seq !== requestSeqRef.current) {
          return;
        }
        setSession(data);
        upsertTrackedRun(data, { backendConfirmed: true });
        setLastPolledAt(new Date().toISOString());
        setPollError(null);

        if (data.status === 'awaiting_plan_approval') {
          setReport(null);
          try {
            const planResp = await apiClient.getSearchPlan(researchId);
            if (seq === requestSeqRef.current) {
              setPlanDetails(planResp);
            }
          } catch {
            if (seq === requestSeqRef.current) {
              setPlanDetails(null);
            }
          }
        } else if (data.status === 'completed') {
          setPlanDetails(null);
          await fetchReport(researchId);
        } else {
          setPlanDetails(null);
          setReport(null);
        }
      } catch (err) {
        if (seq !== requestSeqRef.current) {
          return;
        }
        if (err instanceof ApiError && (err.status === 404 || err.status === 410)) {
          markRunUnconfirmed(researchId);
        }
        const msg =
          err instanceof ApiError
            ? err.detail
            : 'Unable to load research session details.';
        if (silent) {
          setPollError(msg);
        } else {
          setError(msg);
        }
      } finally {
        if (silent) {
          inFlightPollRef.current = false;
        } else {
          setLoading(false);
        }
      }
    },
    [researchId, fetchReport]
  );

  useEffect(() => {
    void fetchStatus();
  }, [fetchStatus]);

  const isExecuting =
    approvalSubmitting && activeApprovalAction === 'approve';

  // Poll GET /api/research/{id} only while execution is active; stop on terminal/wait states.
  useEffect(() => {
    if (!isExecuting || !researchId) {
      return;
    }
    const timerId = window.setInterval(() => {
      void fetchStatus({ silent: true });
    }, 2500);
    return () => {
      window.clearInterval(timerId);
    };
  }, [isExecuting, researchId, fetchStatus]);

  const handleClarifySubmit = async (answers: Record<string, string>) => {
    if (!researchId || clarifySubmitting) return;
    const seq = ++requestSeqRef.current;
    setClarifySubmitting(true);
    setClarifyError(null);
    setActionBanner(null);

    try {
      const updated = await apiClient.submitClarification(researchId, { answers });
      if (seq !== requestSeqRef.current) return;
      setSession(updated);
      upsertTrackedRun(updated, { backendConfirmed: true });
      setLastPolledAt(new Date().toISOString());

      if (updated.status === 'awaiting_clarification') {
        setActionBanner(
          'Clarification answers saved. The agent has follow-up questions to resolve remaining ambiguity.'
        );
      } else if (updated.status === 'awaiting_plan_approval') {
        setActionBanner(
          'Clarification accepted. A search plan has been generated and is awaiting your approval.'
        );
        try {
          const planResp = await apiClient.getSearchPlan(researchId);
          setPlanDetails(planResp);
        } catch {
          setPlanDetails(null);
        }
      } else if (updated.status === 'completed') {
        setActionBanner('Clarification accepted and research completed.');
        await fetchReport(researchId);
      }
    } catch (err) {
      setClarifyError(
        err instanceof ApiError
          ? err.detail
          : 'Unable to submit clarification answers. Please try again.'
      );
      if (err instanceof ApiError && err.status === 409) {
        void fetchStatus();
      }
    } finally {
      setClarifySubmitting(false);
    }
  };

  const handleApprovalSubmit = async (
    payload: ApprovalRequest
  ): Promise<boolean> => {
    if (!researchId || approvalSubmitting) return false;
    const seq = ++requestSeqRef.current;
    setApprovalSubmitting(true);
    setActiveApprovalAction(payload.action);
    setApprovalError(null);
    setActionBanner(null);

    try {
      const updated = await apiClient.submitPlanApproval(researchId, payload);
      if (seq !== requestSeqRef.current) return true;
      setSession(updated);
      upsertTrackedRun(updated, { backendConfirmed: true });
      setLastPolledAt(new Date().toISOString());
      setPollError(null);

      if (payload.action === 'modify' && updated.status === 'awaiting_plan_approval') {
        try {
          const planResp = await apiClient.getSearchPlan(researchId);
          setPlanDetails(planResp);
        } catch {
          setPlanDetails(null);
        }
        setActionBanner(
          'Search plan updated. Please review and approve the modified plan before execution.'
        );
      } else if (updated.status === 'completed') {
        setPlanDetails(null);
        setActionBanner(
          'Search plan approved. Job search, analytics, and Market Brief generation completed.'
        );
        await fetchReport(researchId);
      } else if (updated.status === 'rejected') {
        setPlanDetails(null);
        setActionBanner(
          'Search plan rejected. No job-provider searches were executed.'
        );
      }
      return true;
    } catch (err) {
      setApprovalError(
        err instanceof ApiError
          ? err.detail
          : 'Unable to process search-plan decision. Please try again.'
      );
      if (err instanceof ApiError && err.status === 409) {
        void fetchStatus();
      }
      return false;
    } finally {
      setApprovalSubmitting(false);
      setActiveApprovalAction(null);
    }
  };

  if (loading && !session) {
    return (
      <div className="flex flex-col items-center justify-center rounded-xl border border-slate-200 bg-white py-16 shadow-2xs">
        <Loader2 className="h-6 w-6 animate-spin text-indigo-600" />
        <p className="mt-3 text-sm text-slate-600">
          Loading research session...
        </p>
      </div>
    );
  }

  if (error && !session) {
    return (
      <div className="mx-auto max-w-2xl space-y-4">
        <Link
          to="/history"
          className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-slate-900"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          <span>Back to Research History</span>
        </Link>
        <div
          role="alert"
          className="rounded-xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-800"
        >
          <div className="flex items-start gap-3">
            <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" />
            <div className="space-y-2">
              <p className="font-medium">Unable to load research session</p>
              <p className="text-xs">{error}</p>
              <button
                type="button"
                onClick={() => void fetchStatus()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-rose-300 bg-white px-3 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-100/50"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                <span>Retry</span>
              </button>
            </div>
          </div>
        </div>
      </div>
    );
  }

  if (!session) return null;

  const interrupt = session.pending_interrupt;
  const isClarification =
    session.status === 'awaiting_clarification' &&
    interrupt?.type === 'clarification_request';
  const isPlanApproval =
    session.status === 'awaiting_plan_approval' &&
    interrupt?.type === 'search_plan_approval';

  const clarificationPayload = isClarification
    ? (interrupt as ClarificationInterruptPayload)
    : null;
  const planApprovalPayload = isPlanApproval
    ? (interrupt as SearchPlanApprovalInterruptPayload)
    : null;

  return (
    <div className="mx-auto max-w-5xl space-y-6">
      {/* Breadcrumb + Refresh */}
      <div className="flex items-center justify-between gap-3">
        <Link
          to="/history"
          className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-slate-900"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          <span>Research History</span>
        </Link>

        <button
          type="button"
          onClick={() => void fetchStatus()}
          disabled={loading || clarifySubmitting || approvalSubmitting}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          <span>Refresh Status</span>
        </button>
      </div>

      {/* Transition feedback banner */}
      {actionBanner && (
        <div
          role="status"
          className="flex items-center gap-2.5 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-xs font-medium text-emerald-800"
        >
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
          <span>{actionBanner}</span>
        </div>
      )}

      {/* Session summary card */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-2xs">
        <div className="flex flex-col justify-between gap-4 border-b border-slate-200 pb-4 sm:flex-row sm:items-center">
          <div>
            <p className="font-mono text-xs text-slate-500">
              {session.research_id}
            </p>
            <h2 className="mt-1 text-lg font-semibold text-slate-900">
              {session.original_request}
            </h2>
          </div>
          <StatusBadge status={session.status} />
        </div>

        <dl className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
            <dt className="text-xs font-medium text-slate-500">Job Role</dt>
            <dd className="mt-1 text-sm font-medium text-slate-900">
              {session.progress.role ?? 'Pending clarification'}
            </dd>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
            <dt className="text-xs font-medium text-slate-500">Location</dt>
            <dd className="mt-1 text-sm font-medium text-slate-900">
              {session.progress.location ?? 'Pending clarification'}
            </dd>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
            <dt className="text-xs font-medium text-slate-500">
              Seniority / Work Mode / Currency
            </dt>
            <dd className="mt-1 text-sm font-medium text-slate-900">
              {[
                session.progress.seniority,
                session.progress.work_mode,
                session.progress.currency,
              ]
                .filter(Boolean)
                .join(' · ') || 'Not specified'}
            </dd>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
            <dt className="text-xs font-medium text-slate-500">
              LangGraph Thread ID
            </dt>
            <dd className="mt-1 truncate font-mono text-xs text-slate-800">
              {session.thread_id}
            </dd>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
            <dt className="text-xs font-medium text-slate-500">Created At</dt>
            <dd className="mt-1 text-xs text-slate-800">
              {trackedMeta?.created_at
                ? new Date(trackedMeta.created_at).toLocaleString()
                : 'Persisted on backend'}
            </dd>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
            <dt className="text-xs font-medium text-slate-500">
              Postings Retained
            </dt>
            <dd className="mt-1 text-sm font-medium text-slate-900">
              {session.progress.postings_retained}
            </dd>
          </div>
        </dl>
      </section>

      {/* Truthful Workflow Progress Panel */}
      <ResearchProgressPanel
        session={session}
        isExecuting={isExecuting}
        isPolling={isExecuting}
        lastPolledAt={lastPolledAt}
        pollError={pollError}
        onManualRetry={() => void fetchStatus()}
      />

      {/* Interactive Clarification Form (Phase 3) */}
      {isClarification && clarificationPayload && (
        <ClarificationForm
          interrupt={clarificationPayload}
          clarificationRound={session.progress.clarification_attempts + 1}
          isSubmitting={clarifySubmitting}
          apiError={clarifyError}
          onSubmitAnswers={handleClarifySubmit}
        />
      )}

      {/* Interactive Search Plan Approval (Phase 4) */}
      {isPlanApproval && planApprovalPayload && (
        <SearchPlanReview
          interrupt={planApprovalPayload}
          planReview={planDetails?.search_plan_review ?? null}
          approvalFeedback={planDetails?.approval_feedback ?? null}
          isSubmitting={approvalSubmitting}
          activeAction={activeApprovalAction}
          apiError={approvalError}
          onSubmitApproval={handleApprovalSubmit}
        />
      )}

      {/* Market Brief Dashboard (Phase 5 - Lazy Loaded with Recharts) */}
      {session.status === 'completed' && (
        <>
          {reportLoading && !report && (
            <div className="flex flex-col items-center justify-center rounded-xl border border-slate-200 bg-white py-12 shadow-2xs">
              <Loader2 className="h-5 w-5 animate-spin text-indigo-600" />
              <p className="mt-2.5 text-xs text-slate-600">
                Loading Market Brief dashboard...
              </p>
            </div>
          )}

          {reportError && !report && (
            <div
              role="alert"
              className="flex items-start justify-between gap-3 rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-800"
            >
              <div className="flex items-start gap-2.5">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
                <span>{reportError}</span>
              </div>
              <button
                type="button"
                onClick={() => void fetchReport(session.research_id)}
                className="rounded-md border border-rose-300 bg-white px-2.5 py-1 font-medium text-rose-700 hover:bg-rose-100/50"
              >
                Retry
              </button>
            </div>
          )}

          {report && (
            <Suspense
              fallback={
                <div className="flex flex-col items-center justify-center rounded-xl border border-slate-200 bg-white py-12 shadow-2xs">
                  <Loader2 className="h-5 w-5 animate-spin text-indigo-600" />
                  <p className="mt-2.5 text-xs text-slate-600">
                    Loading analytics charts...
                  </p>
                </div>
              }
            >
              <LazyMarketBriefDashboard
                researchId={session.research_id}
                role={session.progress.role}
                location={session.progress.location}
                report={report}
              />
            </Suspense>
          )}
        </>
      )}

      {(session.status === 'rejected' || session.status === 'failed') && (
        <section className="rounded-xl border border-slate-200 bg-slate-100 p-5 text-xs text-slate-700">
          <div className="flex items-center gap-2.5 font-medium">
            <XCircle className="h-4 w-4 text-slate-600" />
            <span>
              {session.status === 'rejected'
                ? 'Search plan was rejected. Job-provider searches were not executed (0 postings fetched).'
                : 'This research session failed to complete.'}
            </span>
          </div>
        </section>
      )}

      {session.errors.length > 0 && (
        <details className="rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-700 shadow-2xs">
          <summary className="cursor-pointer select-none font-semibold text-slate-800">
            Technical Diagnostics ({session.errors.length})
          </summary>
          <ul className="mt-3 list-disc space-y-1 border-t border-slate-200 pt-3 pl-4 font-mono text-[11px] text-slate-600">
            {session.errors.map((err, idx) => (
              <li key={`${idx}-${err}`}>{err}</li>
            ))}
          </ul>
        </details>
      )}
    </div>
  );
}
