import { Loader2 } from 'lucide-react';
import { lazy, Suspense } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { AppLayout } from './components/layout/AppLayout';

const DashboardPage = lazy(() =>
  import('./pages/DashboardPage').then((m) => ({ default: m.DashboardPage }))
);
const NewResearchPage = lazy(() =>
  import('./pages/NewResearchPage').then((m) => ({
    default: m.NewResearchPage,
  }))
);
const ResearchDetailsPage = lazy(() =>
  import('./pages/ResearchDetailsPage').then((m) => ({
    default: m.ResearchDetailsPage,
  }))
);
const ResearchHistoryPage = lazy(() =>
  import('./pages/ResearchHistoryPage').then((m) => ({
    default: m.ResearchHistoryPage,
  }))
);
const SettingsPage = lazy(() =>
  import('./pages/SettingsPage').then((m) => ({ default: m.SettingsPage }))
);

function RouteFallback() {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-slate-200 bg-white py-16 shadow-2xs">
      <Loader2 className="h-5 w-5 animate-spin text-indigo-600" />
      <p className="mt-2.5 text-xs text-slate-600">Loading view...</p>
    </div>
  );
}

export function App() {
  return (
    <BrowserRouter>
      <Suspense fallback={<RouteFallback />}>
        <Routes>
          <Route element={<AppLayout />}>
            <Route path="/" element={<DashboardPage />} />
            <Route path="/research/new" element={<NewResearchPage />} />
            <Route
              path="/research/:researchId"
              element={<ResearchDetailsPage />}
            />
            <Route path="/history" element={<ResearchHistoryPage />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </Suspense>
    </BrowserRouter>
  );
}

export default App;
