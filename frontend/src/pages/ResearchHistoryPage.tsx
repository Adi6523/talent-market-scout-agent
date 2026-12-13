import { CheckCircle2, CloudOff, History, PlusCircle, RefreshCw } from 'lucide-react';
import { useState } from 'react';
import { Link } from 'react-router-dom';
import { apiClient, ApiError } from '../api/client';
import { StatusBadge } from '../components/ui/StatusBadge';
import type { TrackedResearchRun } from '../types/api';
import {
  loadTrackedRuns,
  markRunUnconfirmed,
  upsertTrackedRun,
} from '../utils/storage';

export function ResearchHistoryPage() {
  const [runs, setRuns] = useState<TrackedResearchRun[]>(() => loadTrackedRuns());
  const [syncing, setSyncing] = useState(false);
  const [syncMessage, setSyncMessage] = useState<string | null>(null);

  const handleSyncAll = async () => {
    if (syncing || runs.length === 0) return;
    setSyncing(true);
    setSyncMessage(null);
    let confirmedCount = 0;
    let missingCount = 0;

    for (const run of runs) {
      try {
        const latest = await apiClient.getResearchStatus(run.research_id);
        upsertTrackedRun(latest, { backendConfirmed: true });
        confirmedCount += 1;
      } catch (err) {
        if (err instanceof ApiError && (err.status === 404 || err.status === 410)) {
          markRunUnconfirmed(run.research_id);
          missingCount += 1;
        }
      }
    }

    setRuns(loadTrackedRuns());
    setSyncMessage(
      `Synced ${confirmedCount} session(s) with backend` +
        (missingCount > 0 ? ` (${missingCount} not found on backend).` : '.')
    );
    setSyncing(false);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Session History
          </h2>
          <p className="text-xs text-slate-500">
            Locally indexed research sessions with backend SQLite confirmation
            status.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {runs.length > 0 && (
            <button
              type="button"
              disabled={syncing}
              onClick={() => void handleSyncAll()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${syncing ? 'animate-spin' : ''}`}
              />
              <span>{syncing ? 'Syncing...' : 'Sync with Backend'}</span>
            </button>
          )}
          <Link
            to="/research/new"
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-indigo-700"
          >
            <PlusCircle className="h-3.5 w-3.5" />
            <span>New Research</span>
          </Link>
        </div>
      </div>

      {syncMessage && (
        <div
          role="status"
          className="rounded-lg border border-indigo-200 bg-indigo-50 px-3.5 py-2.5 text-xs text-indigo-900"
        >
          {syncMessage}
        </div>
      )}

      {runs.length === 0 ? (
        <div className="flex flex-col items-center justify-center rounded-xl border border-slate-200 bg-white px-6 py-16 text-center shadow-2xs">
          <div className="flex h-12 w-12 items-center justify-center rounded-full bg-slate-100 text-slate-500">
            <History className="h-5 w-5" />
          </div>
          <h3 className="mt-4 text-sm font-semibold text-slate-900">
            No research runs recorded
          </h3>
          <p className="mt-1 max-w-sm text-xs text-slate-500">
            Start a hiring market research session to track its status,
            thread ID, and Market Brief here.
          </p>
        </div>
      ) : (
        <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white shadow-2xs">
          <table className="min-w-full divide-y divide-slate-200 text-left text-sm">
            <thead className="bg-slate-50 text-xs font-medium uppercase tracking-wide text-slate-500">
              <tr>
                <th className="px-5 py-3">Role & Location</th>
                <th className="px-5 py-3">Research ID</th>
                <th className="px-5 py-3">Status</th>
                <th className="px-5 py-3">Verification</th>
                <th className="px-5 py-3">Created</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {runs.map((run) => (
                <tr key={run.research_id} className="hover:bg-slate-50/70">
                  <td className="px-5 py-3.5">
                    <Link
                      to={`/research/${encodeURIComponent(run.research_id)}`}
                      className="font-medium text-indigo-700 hover:underline"
                    >
                      {run.role && run.location
                        ? `${run.role} — ${run.location}`
                        : run.original_request}
                    </Link>
                    <p className="mt-0.5 max-w-md truncate text-xs text-slate-500">
                      {run.original_request}
                    </p>
                  </td>
                  <td className="px-5 py-3.5 font-mono text-xs text-slate-600">
                    {run.research_id}
                  </td>
                  <td className="px-5 py-3.5">
                    <StatusBadge status={run.status} />
                  </td>
                  <td className="px-5 py-3.5 text-xs">
                    {run.backend_confirmed ? (
                      <span className="inline-flex items-center gap-1 text-emerald-700">
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        <span>Backend confirmed</span>
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-amber-700">
                        <CloudOff className="h-3.5 w-3.5" />
                        <span>Local index only</span>
                      </span>
                    )}
                  </td>
                  <td className="px-5 py-3.5 text-xs text-slate-500">
                    {new Date(run.created_at).toLocaleString()}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
