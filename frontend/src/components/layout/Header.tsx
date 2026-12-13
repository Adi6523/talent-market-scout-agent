import { Activity, Menu, RefreshCw } from 'lucide-react';
import type { HealthResponse } from '../../types/api';

interface HeaderProps {
  title: string;
  subtitle?: string;
  onOpenSidebar: () => void;
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError: string | null;
  onRefreshHealth: () => void;
}

export function Header({
  title,
  subtitle,
  onOpenSidebar,
  health,
  healthLoading,
  healthError,
  onRefreshHealth,
}: HeaderProps) {
  const isHealthy = health?.status === 'ok';

  return (
    <header className="sticky top-0 z-20 flex h-16 items-center justify-between border-b border-slate-200 bg-white/95 px-4 backdrop-blur-xs sm:px-6">
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onOpenSidebar}
          className="rounded-lg border border-slate-200 p-2 text-slate-600 hover:bg-slate-100 hover:text-slate-900 lg:hidden"
          aria-label="Open navigation"
        >
          <Menu className="h-4 w-4" />
        </button>
        <div>
          <h1 className="text-base font-semibold text-slate-900 sm:text-lg">
            {title}
          </h1>
          {subtitle && (
            <p className="hidden text-xs text-slate-500 sm:block">{subtitle}</p>
          )}
        </div>
      </div>

      <div className="flex items-center gap-2.5">
        <button
          type="button"
          onClick={onRefreshHealth}
          title={healthError ?? 'Check backend health'}
          className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium transition-colors ${
            healthLoading
              ? 'border-slate-200 bg-slate-50 text-slate-600'
              : isHealthy
              ? 'border-emerald-200 bg-emerald-50 text-emerald-700 hover:bg-emerald-100/70'
              : 'border-rose-200 bg-rose-50 text-rose-700 hover:bg-rose-100/70'
          }`}
        >
          <Activity className="h-3.5 w-3.5" />
          <span>
            {healthLoading
              ? 'Checking API...'
              : isHealthy
              ? `API Online (v${health.version})`
              : 'API Offline'}
          </span>
          <RefreshCw
            className={`h-3 w-3 opacity-70 ${healthLoading ? 'animate-spin' : ''}`}
          />
        </button>
      </div>
    </header>
  );
}
