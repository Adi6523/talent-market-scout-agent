import type { ResearchStatusResponse, TrackedResearchRun } from '../types/api';

const STORAGE_KEY = 'tms_tracked_runs_v1';

export function loadTrackedRuns(): TrackedResearchRun[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.map((item) => ({
      ...(item as TrackedResearchRun),
      backend_confirmed: Boolean((item as Partial<TrackedResearchRun>).backend_confirmed ?? true),
      last_synced_at: (item as Partial<TrackedResearchRun>).last_synced_at ?? null,
    }));
  } catch {
    return [];
  }
}

export function upsertTrackedRun(
  res: ResearchStatusResponse,
  options?: { backendConfirmed?: boolean }
): TrackedResearchRun[] {
  const existing = loadTrackedRuns();
  const prev = existing.find((item) => item.research_id === res.research_id);
  const now = new Date().toISOString();
  const confirmed = options?.backendConfirmed ?? true;

  const updatedEntry: TrackedResearchRun = {
    research_id: res.research_id,
    thread_id: res.thread_id,
    original_request: res.original_request,
    role: res.progress.role,
    location: res.progress.location,
    status: res.status,
    market_brief_generated: res.progress.market_brief_generated,
    backend_confirmed: confirmed,
    last_synced_at: confirmed ? now : prev?.last_synced_at ?? null,
    created_at: prev?.created_at ?? now,
    updated_at: now,
  };

  const next = [
    updatedEntry,
    ...existing.filter((item) => item.research_id !== res.research_id),
  ];

  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  } catch {
    // Ignore storage unavailability.
  }

  return next;
}

export function markRunUnconfirmed(researchId: string): TrackedResearchRun[] {
  const existing = loadTrackedRuns();
  const next = existing.map((item) =>
    item.research_id === researchId
      ? { ...item, backend_confirmed: false }
      : item
  );
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  } catch {
    // Ignore storage unavailability.
  }
  return next;
}

export function clearTrackedRuns(): void {
  try {
    localStorage.removeItem(STORAGE_KEY);
  } catch {
    // Ignore storage unavailability.
  }
}
