import type {
  ApprovalRequest,
  ClarifyResearchRequest,
  HealthResponse,
  MarketBriefReportResponse,
  ResearchStatusResponse,
  SearchPlanResponse,
  StartResearchRequest,
} from '../types/api';

const RAW_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ??
  (import.meta.env.DEV ? 'http://127.0.0.1:8000' : '');
const API_BASE_URL = RAW_BASE_URL.replace(/\/+$/, '');
const DISPLAY_BASE_URL =
  API_BASE_URL ||
  (typeof window !== 'undefined' ? window.location.origin : '');

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

function formatErrorDetail(status: number, rawBody: unknown): string {
  if (rawBody && typeof rawBody === 'object' && 'detail' in rawBody) {
    const detail = (rawBody as { detail: unknown }).detail;
    if (typeof detail === 'string' && detail.trim()) {
      return detail.trim();
    }
    if (Array.isArray(detail) && detail.length > 0) {
      const messages = detail
        .map((item) => {
          if (item && typeof item === 'object' && 'msg' in item) {
            return String((item as { msg: unknown }).msg);
          }
          return '';
        })
        .filter(Boolean);
      if (messages.length > 0) {
        return messages.join(' ');
      }
    }
  }

  switch (status) {
    case 400:
      return 'The request was invalid. Please review your input and try again.';
    case 404:
      return 'The requested research session could not be found.';
    case 409:
      return 'This research session is not in a valid state for that action.';
    case 410:
      return 'The saved checkpoint state for this research session is missing or expired.';
    case 422:
      return 'Validation failed. Please check the required fields.';
    case 500:
      return 'The backend encountered an error while processing your request.';
    default:
      return `Request failed with status ${status}.`;
  }
}

async function requestJson<T>(
  path: string,
  init?: RequestInit,
  timeoutMs = 120_000
): Promise<T> {
  const url = `${API_BASE_URL}${path}`;
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), timeoutMs);
  let response: Response;

  try {
    response = await fetch(url, {
      ...init,
      signal: controller.signal,
      headers: {
        'Content-Type': 'application/json',
        ...(init?.headers ?? {}),
      },
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new ApiError(
        408,
        'The request timed out while waiting for the backend service. Please try again.'
      );
    }
    throw new ApiError(
      0,
      `Unable to reach the backend service at ${DISPLAY_BASE_URL}. Please ensure FastAPI is running.`
    );
  } finally {
    window.clearTimeout(timeoutId);
  }

  if (!response.ok) {
    let parsedBody: unknown = null;
    try {
      parsedBody = await response.json();
    } catch {
      parsedBody = null;
    }
    throw new ApiError(response.status, formatErrorDetail(response.status, parsedBody));
  }

  return (await response.json()) as T;
}

export const apiClient = {
  getBaseUrl(): string {
    return DISPLAY_BASE_URL;
  },

  getDocsUrl(): string {
    return `${API_BASE_URL}/docs`;
  },

  checkHealth(): Promise<HealthResponse> {
    return requestJson<HealthResponse>('/api/health', { method: 'GET' });
  },

  startResearch(payload: StartResearchRequest): Promise<ResearchStatusResponse> {
    return requestJson<ResearchStatusResponse>('/api/research', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  getResearchStatus(researchId: string): Promise<ResearchStatusResponse> {
    return requestJson<ResearchStatusResponse>(
      `/api/research/${encodeURIComponent(researchId)}`
    );
  },

  submitClarification(
    researchId: string,
    payload: ClarifyResearchRequest
  ): Promise<ResearchStatusResponse> {
    return requestJson<ResearchStatusResponse>(
      `/api/research/${encodeURIComponent(researchId)}/clarify`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      }
    );
  },

  getSearchPlan(researchId: string): Promise<SearchPlanResponse> {
    return requestJson<SearchPlanResponse>(
      `/api/research/${encodeURIComponent(researchId)}/plan`
    );
  },

  submitPlanApproval(
    researchId: string,
    payload: ApprovalRequest
  ): Promise<ResearchStatusResponse> {
    return requestJson<ResearchStatusResponse>(
      `/api/research/${encodeURIComponent(researchId)}/approve`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      }
    );
  },

  getReport(researchId: string): Promise<MarketBriefReportResponse> {
    return requestJson<MarketBriefReportResponse>(
      `/api/research/${encodeURIComponent(researchId)}/report`
    );
  },

  async downloadReport(
    researchId: string,
    format: 'json' | 'markdown'
  ): Promise<{ blob: Blob; filename: string }> {
    const url = `${API_BASE_URL}/api/research/${encodeURIComponent(
      researchId
    )}/download?format=${format}`;
    let response: Response;

    try {
      response = await fetch(url, { method: 'GET' });
    } catch {
      throw new ApiError(
        0,
        `Unable to reach the backend service at ${API_BASE_URL}. Please ensure FastAPI is running.`
      );
    }

    if (!response.ok) {
      let parsedBody: unknown = null;
      try {
        parsedBody = await response.json();
      } catch {
        parsedBody = null;
      }
      throw new ApiError(
        response.status,
        formatErrorDetail(response.status, parsedBody)
      );
    }

    const disposition = response.headers.get('content-disposition') ?? '';
    const match = disposition.match(/filename="?([^"]+)"?/i);
    const defaultExt = format === 'json' ? 'json' : 'md';
    const filename = match?.[1] ?? `market_brief_${researchId}.${defaultExt}`;
    const blob = await response.blob();
    return { blob, filename };
  },
};
