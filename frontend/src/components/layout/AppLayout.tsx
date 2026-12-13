import { useCallback, useEffect, useState } from 'react';
import { Outlet, useLocation } from 'react-router-dom';
import { apiClient, ApiError } from '../../api/client';
import type { HealthResponse } from '../../types/api';
import { Header } from './Header';
import { Sidebar } from './Sidebar';

const ROUTE_META: Record<string, { title: string; subtitle: string }> = {
  '/': {
    title: 'Dashboard',
    subtitle: 'Overview of talent market research activity and verified reports',
  },
  '/research/new': {
    title: 'New Research',
    subtitle: 'Configure a hiring market intelligence request',
  },
  '/history': {
    title: 'Research History',
    subtitle: 'Previously tracked LangGraph research sessions',
  },
  '/settings': {
    title: 'Settings',
    subtitle: 'Backend connectivity, environment, and API diagnostics',
  },
};

export function AppLayout() {
  const location = useLocation();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState<string | null>(null);

  const refreshHealth = useCallback(async () => {
    setHealthLoading(true);
    setHealthError(null);
    try {
      const data = await apiClient.checkHealth();
      setHealth(data);
    } catch (err) {
      setHealth(null);
      setHealthError(
        err instanceof ApiError ? err.detail : 'Unable to connect to backend API'
      );
    } finally {
      setHealthLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

  const meta =
    ROUTE_META[location.pathname] ??
    (location.pathname.startsWith('/research/')
      ? {
          title: 'Research Details',
          subtitle: 'Live LangGraph session status and pending actions',
        }
      : {
          title: 'Talent Market Scout',
          subtitle: 'AI Hiring Intelligence',
        });

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900">
      <Sidebar open={sidebarOpen} onClose={() => setSidebarOpen(false)} />

      <div className="flex min-w-0 flex-1 flex-col">
        <Header
          title={meta.title}
          subtitle={meta.subtitle}
          onOpenSidebar={() => setSidebarOpen(true)}
          health={health}
          healthLoading={healthLoading}
          healthError={healthError}
          onRefreshHealth={() => void refreshHealth()}
        />

        <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6 sm:px-6 lg:px-8">
          <Outlet context={{ health, healthLoading, healthError, refreshHealth }} />
        </main>
      </div>
    </div>
  );
}
