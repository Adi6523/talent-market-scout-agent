import {
  Activity,
  ArrowRight,
  BarChart3,
  Clock,
  FileText,
  FolderSearch,
  PlusCircle,
} from 'lucide-react';
import { Link, useOutletContext } from 'react-router-dom';
import { StatusBadge } from '../components/ui/StatusBadge';
import type { HealthResponse } from '../types/api';
import { loadTrackedRuns } from '../utils/storage';

interface OutletContextValue {
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError: string | null;
}

export function DashboardPage() {
  const { health, healthLoading } = useOutletContext<OutletContextValue>();
  const runs = loadTrackedRuns();

  const completedReports = runs.filter((r) => r.market_brief_generated);
  const pendingReviews = runs.filter(
    (r) =>
      r.status === 'awaiting_clarification' ||
      r.status === 'awaiting_plan_approval'
  );

  return (
    <div className="space-y-6">
      {/* Quick-start banner */}
      <section className="flex flex-col justify-between gap-4 rounded-xl border border-slate-200 bg-white p-6 shadow-2xs sm:flex-row sm:items-center">
        <div className="space-y-1">
          <h2 className="text-lg font-semibold text-slate-900">
            Talent Market Intelligence Workspace
          </h2>
          <p className="max-w-2xl text-sm text-slate-600">
            Launch an AI-assisted hiring market search, review the proposed
            search plan, and generate an evidence-backed Market Brief.
          </p>
        </div>
        <Link
          to="/research/new"
          className="inline-flex shrink-0 items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white shadow-xs transition-colors hover:bg-indigo-700"
        >
          <PlusCircle className="h-4 w-4" />
          <span>Quick-Start Research</span>
        </Link>
      </section>

      {/* Summary metrics */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium uppercase tracking-wide text-slate-500">
              Total Research Runs
            </span>
            <BarChart3 className="h-4 w-4 text-indigo-600" />
          </div>
          <p className="mt-3 text-2xl font-semibold text-slate-900">
            {runs.length}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Tracked in this browser workspace
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium uppercase tracking-wide text-slate-500">
              Generated Reports
            </span>
            <FileText className="h-4 w-4 text-indigo-600" />
          </div>
          <p className="mt-3 text-2xl font-semibold text-slate-900">
            {completedReports.length}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Validated Market Briefs ready
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium uppercase tracking-wide text-slate-500">
              Pending Reviews
            </span>
            <Clock className="h-4 w-4 text-amber-600" />
          </div>
          <p className="mt-3 text-2xl font-semibold text-slate-900">
            {pendingReviews.length}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Awaiting clarification or plan approval
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium uppercase tracking-wide text-slate-500">
              Backend API
            </span>
            <Activity className="h-4 w-4 text-emerald-600" />
          </div>
          <p className="mt-3 text-2xl font-semibold text-slate-900">
            {healthLoading
              ? '...'
              : health?.status === 'ok'
              ? 'Online'
              : 'Offline'}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {health
              ? `FastAPI v${health.version} (${health.checkpointer_backend})`
              : 'Verify connection in Settings'}
          </p>
        </div>
      </section>

      {/* Activity and recent reports */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Recent Research Activity */}
        <div className="flex flex-col rounded-xl border border-slate-200 bg-white shadow-2xs">
          <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4">
            <h3 className="text-sm font-semibold text-slate-900">
              Recent Research Activity
            </h3>
            <Link
              to="/history"
              className="inline-flex items-center gap-1 text-xs font-medium text-indigo-600 hover:text-indigo-700"
            >
              <span>View all</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>

          {runs.length === 0 ? (
            <div className="flex flex-1 flex-col items-center justify-center px-6 py-12 text-center">
              <div className="flex h-11 w-11 items-center justify-center rounded-full bg-slate-100 text-slate-500">
                <FolderSearch className="h-5 w-5" />
              </div>
              <p className="mt-3 text-sm font-medium text-slate-900">
                No research activity yet
              </p>
              <p className="mt-1 max-w-xs text-xs text-slate-500">
                Start your first talent market search to see live progress,
                clarifications, and approval checkpoints here.
              </p>
              <Link
                to="/research/new"
                className="mt-4 inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <PlusCircle className="h-3.5 w-3.5 text-indigo-600" />
                <span>Start Research</span>
              </Link>
            </div>
          ) : (
            <ul className="divide-y divide-slate-200">
              {runs.slice(0, 5).map((run) => (
                <li key={run.research_id}>
                  <Link
                    to={`/research/${encodeURIComponent(run.research_id)}`}
                    className="flex items-center justify-between gap-3 px-5 py-3.5 transition-colors hover:bg-slate-50"
                  >
                    <div className="min-w-0">
                      <p className="truncate text-sm font-medium text-slate-900">
                        {run.role && run.location
                          ? `${run.role} — ${run.location}`
                          : run.original_request}
                      </p>
                      <p className="mt-0.5 text-xs text-slate-500">
                        {run.research_id} ·{' '}
                        {run.backend_confirmed
                          ? 'Backend confirmed'
                          : 'Local index'}
                      </p>
                    </div>
                    <StatusBadge status={run.status} />
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </div>

        {/* Recent Reports */}
        <div className="flex flex-col rounded-xl border border-slate-200 bg-white shadow-2xs">
          <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4">
            <h3 className="text-sm font-semibold text-slate-900">
              Recent Reports
            </h3>
            <span className="text-xs text-slate-500">
              {completedReports.length} available
            </span>
          </div>

          {completedReports.length === 0 ? (
            <div className="flex flex-1 flex-col items-center justify-center px-6 py-12 text-center">
              <div className="flex h-11 w-11 items-center justify-center rounded-full bg-slate-100 text-slate-500">
                <FileText className="h-5 w-5" />
              </div>
              <p className="mt-3 text-sm font-medium text-slate-900">
                No reports generated yet
              </p>
              <p className="mt-1 max-w-xs text-xs text-slate-500">
                Completed Market Briefs with verified demand, compensation, and
                skills evidence will appear here.
              </p>
            </div>
          ) : (
            <ul className="divide-y divide-slate-200">
              {completedReports.slice(0, 5).map((run) => (
                <li key={run.research_id}>
                  <Link
                    to={`/research/${encodeURIComponent(run.research_id)}`}
                    className="flex items-center justify-between gap-3 px-5 py-3.5 transition-colors hover:bg-slate-50"
                  >
                    <div className="min-w-0">
                      <p className="truncate text-sm font-medium text-slate-900">
                        {run.role && run.location
                          ? `${run.role} — ${run.location}`
                          : run.original_request}
                      </p>
                      <p className="mt-0.5 text-xs text-slate-500">
                        Updated {new Date(run.updated_at).toLocaleString()}
                      </p>
                    </div>
                    <span className="rounded-md border border-indigo-200 bg-indigo-50 px-2.5 py-1 text-xs font-medium text-indigo-700">
                      Market Brief
                    </span>
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </div>
      </section>
    </div>
  );
}
