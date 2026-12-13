import { CheckCircle2, Clock, Loader2, Radio, XCircle } from 'lucide-react';
import type { ResearchStatusResponse } from '../../types/api';

interface ResearchProgressPanelProps {
  session: ResearchStatusResponse;
  isExecuting: boolean;
  isPolling: boolean;
  lastPolledAt: string | null;
  pollError: string | null;
  onManualRetry: () => void;
}

export function ResearchProgressPanel({
  session,
  isExecuting,
  isPolling,
  lastPolledAt,
  pollError,
  onManualRetry,
}: ResearchProgressPanelProps) {
  const { progress, status } = session;

  const stages = [
    {
      label: 'Request Intake & Clarity',
      done: progress.is_clear === true || progress.clarification_completed,
      active: status === 'awaiting_clarification',
    },
    {
      label: 'Search Plan Review',
      done: progress.search_plan_approval_status === 'approved',
      active: status === 'awaiting_plan_approval',
    },
    {
      label: 'Provider Search & Analytics',
      done: status === 'completed' || progress.postings_retained > 0,
      active: isExecuting && status !== 'completed',
    },
    {
      label: 'Market Brief Generation',
      done: progress.market_brief_generated,
      active: isExecuting && progress.postings_retained > 0 && !progress.market_brief_generated,
    },
  ];

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
      <div className="flex flex-col justify-between gap-3 border-b border-slate-200 pb-3.5 sm:flex-row sm:items-center">
        <div className="flex items-center gap-2.5">
          {isExecuting ? (
            <Loader2 className="h-4 w-4 animate-spin text-indigo-600" />
          ) : (
            <Radio
              className={`h-4 w-4 ${
                isPolling ? 'text-indigo-600' : 'text-slate-400'
              }`}
            />
          )}
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              {isExecuting
                ? 'Research Execution In Progress'
                : 'Workflow Progress'}
            </h3>
            <p className="text-[11px] text-slate-500">
              {isExecuting
                ? 'Polling GET /api/research/{id} for backend state updates...'
                : lastPolledAt
                ? `Last synced with backend at ${new Date(
                    lastPolledAt
                  ).toLocaleTimeString()}`
                : 'Synced with backend state'}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3 text-xs text-slate-600">
          <span>
            Expansion rounds:{' '}
            <strong className="text-slate-900">
              {progress.expansion_rounds_used}
            </strong>
          </span>
          <span>
            Retained postings:{' '}
            <strong className="text-slate-900">
              {progress.postings_retained}
            </strong>
          </span>
          <span>
            Brief:{' '}
            <strong className="text-slate-900">
              {progress.market_brief_generated ? 'Ready' : 'Not yet'}
            </strong>
          </span>
        </div>
      </div>

      {/* Truthful stage indicators */}
      <div className="mt-4 grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
        {stages.map((stage) => (
          <div
            key={stage.label}
            className={`flex items-center gap-2 rounded-lg border px-3 py-2 text-xs font-medium ${
              stage.done
                ? 'border-emerald-200 bg-emerald-50/70 text-emerald-800'
                : stage.active
                ? 'border-indigo-200 bg-indigo-50 text-indigo-800'
                : status === 'rejected' || status === 'failed'
                ? 'border-slate-200 bg-slate-50 text-slate-400'
                : 'border-slate-200 bg-slate-50 text-slate-600'
            }`}
          >
            {stage.done ? (
              <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-600" />
            ) : stage.active ? (
              <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-indigo-600" />
            ) : status === 'rejected' || status === 'failed' ? (
              <XCircle className="h-3.5 w-3.5 shrink-0 text-slate-400" />
            ) : (
              <Clock className="h-3.5 w-3.5 shrink-0 text-slate-400" />
            )}
            <span className="truncate">{stage.label}</span>
          </div>
        ))}
      </div>

      {pollError && (
        <div
          role="alert"
          className="mt-3 flex items-center justify-between gap-3 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900"
        >
          <span>Temporary polling error: {pollError}</span>
          <button
            type="button"
            onClick={onManualRetry}
            className="rounded border border-amber-300 bg-white px-2.5 py-1 font-medium text-amber-800 hover:bg-amber-100/60"
          >
            Retry Now
          </button>
        </div>
      )}
    </section>
  );
}
