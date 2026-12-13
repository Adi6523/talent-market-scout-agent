import { useState } from 'react';
import { useNavigate, useOutletContext } from 'react-router-dom';
import { apiClient, ApiError } from '../api/client';
import { NewResearchForm } from '../components/research/NewResearchForm';
import type { HealthResponse } from '../types/api';
import { upsertTrackedRun } from '../utils/storage';

interface OutletContextValue {
  health: HealthResponse | null;
}

export function NewResearchPage() {
  const navigate = useNavigate();
  const { health } = useOutletContext<OutletContextValue>();
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [apiError, setApiError] = useState<string | null>(null);

  const handleSubmitRequest = async (composedRequest: string) => {
    setIsSubmitting(true);
    setApiError(null);
    try {
      const response = await apiClient.startResearch({ request: composedRequest });
      upsertTrackedRun(response);
      navigate(`/research/${encodeURIComponent(response.research_id)}`);
    } catch (err) {
      setApiError(
        err instanceof ApiError
          ? err.detail
          : 'An unexpected error occurred while starting the research session.'
      );
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-2xs">
        <div className="mb-5 space-y-1">
          <h2 className="text-base font-semibold text-slate-900">
            Start New Talent Market Research
          </h2>
          <p className="text-xs text-slate-500">
            Enter a target job role and location. The LangGraph agent will parse
            your request, ask clarifying questions if ambiguous, or prepare a
            search plan for your approval.
          </p>
        </div>

        <NewResearchForm
          onSubmitRequest={handleSubmitRequest}
          isSubmitting={isSubmitting}
          apiError={apiError}
          backendOnline={health?.status === 'ok'}
        />
      </section>
    </div>
  );
}
