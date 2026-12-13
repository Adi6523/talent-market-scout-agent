import { CheckCircle2, ExternalLink, RefreshCw, Server, XCircle } from 'lucide-react';
import { useOutletContext } from 'react-router-dom';
import { apiClient } from '../api/client';
import type { HealthResponse } from '../types/api';

interface OutletContextValue {
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError: string | null;
  refreshHealth: () => void;
}

export function SettingsPage() {
  const { health, healthLoading, healthError, refreshHealth } =
    useOutletContext<OutletContextValue>();

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-2xs">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-indigo-50 text-indigo-600">
              <Server className="h-5 w-5" />
            </div>
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Backend API Connection
              </h2>
              <p className="text-xs text-slate-500">
                Configured via <code className="font-mono">VITE_API_BASE_URL</code>
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={refreshHealth}
            disabled={healthLoading}
            className="inline-flex items-center justify-center gap-2 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${healthLoading ? 'animate-spin' : ''}`}
            />
            <span>Test Connection</span>
          </button>
        </div>

        <dl className="mt-6 grid grid-cols-1 gap-4 border-t border-slate-200 pt-5 sm:grid-cols-2">
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
            <dt className="text-xs font-medium text-slate-500">Base URL</dt>
            <dd className="mt-1 font-mono text-xs text-slate-900">
              {apiClient.getBaseUrl()}
            </dd>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
            <dt className="text-xs font-medium text-slate-500">Health Status</dt>
            <dd className="mt-1 flex items-center gap-1.5 text-xs font-medium">
              {health?.status === 'ok' ? (
                <>
                  <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                  <span className="text-emerald-700">
                    Healthy ({health.service})
                  </span>
                </>
              ) : (
                <>
                  <XCircle className="h-4 w-4 text-rose-600" />
                  <span className="text-rose-700">
                    {healthError ?? 'Unavailable'}
                  </span>
                </>
              )}
            </dd>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
            <dt className="text-xs font-medium text-slate-500">API Version</dt>
            <dd className="mt-1 font-mono text-xs text-slate-900">
              {health?.version ?? '—'}
            </dd>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
            <dt className="text-xs font-medium text-slate-500">
              Checkpointer Backend
            </dt>
            <dd className="mt-1 font-mono text-xs text-slate-900">
              {health?.checkpointer_backend ?? '—'}
            </dd>
          </div>
        </dl>

        <div className="mt-5 flex items-center justify-between border-t border-slate-200 pt-4 text-xs">
          <span className="text-slate-500">
            Interactive OpenAPI / Swagger documentation
          </span>
          <a
            href={apiClient.getDocsUrl()}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 font-medium text-indigo-600 hover:text-indigo-700"
          >
            <span>Open Swagger Docs</span>
            <ExternalLink className="h-3.5 w-3.5" />
          </a>
        </div>
      </section>
    </div>
  );
}
