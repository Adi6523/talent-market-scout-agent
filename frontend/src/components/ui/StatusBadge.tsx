import type { ResearchRunStatus } from '../../types/api';

const STATUS_STYLES: Record<ResearchRunStatus, { label: string; classes: string }> = {
  awaiting_clarification: {
    label: 'Awaiting Clarification',
    classes: 'bg-amber-50 text-amber-700 border-amber-200',
  },
  awaiting_plan_approval: {
    label: 'Awaiting Plan Approval',
    classes: 'bg-indigo-50 text-indigo-700 border-indigo-200',
  },
  completed: {
    label: 'Completed',
    classes: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  },
  rejected: {
    label: 'Rejected',
    classes: 'bg-slate-100 text-slate-700 border-slate-200',
  },
  failed: {
    label: 'Failed',
    classes: 'bg-rose-50 text-rose-700 border-rose-200',
  },
};

export function StatusBadge({ status }: { status: ResearchRunStatus }) {
  const cfg = STATUS_STYLES[status];
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-medium ${cfg.classes}`}
    >
      {cfg.label}
    </span>
  );
}
