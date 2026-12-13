import { AlertCircle, Loader2, Search, Sparkles } from 'lucide-react';
import { useMemo, useState } from 'react';

export interface NewResearchFormValues {
  role: string;
  location: string;
  seniority: string;
  workMode: string;
  currency: string;
}

interface NewResearchFormProps {
  onSubmitRequest: (composedRequest: string) => Promise<void>;
  isSubmitting: boolean;
  apiError: string | null;
  backendOnline: boolean;
}

interface ExamplePreset {
  label: string;
  values: NewResearchFormValues;
}

const SENIORITY_OPTIONS = ['', 'Junior', 'Mid-level', 'Senior', 'Staff', 'Lead'];
const WORK_MODE_OPTIONS = ['', 'Onsite', 'Hybrid', 'Remote'];
const CURRENCY_OPTIONS = ['', 'INR', 'USD', 'EUR', 'GBP', 'CAD', 'AUD'];

const EXAMPLE_PRESETS: ExamplePreset[] = [
  {
    label: 'Data Analyst in Bangalore, India',
    values: {
      role: 'Data Analyst',
      location: 'Bangalore, India',
      seniority: '',
      workMode: '',
      currency: 'INR',
    },
  },
  {
    label: 'Machine Learning Engineer in Pune, India',
    values: {
      role: 'Machine Learning Engineer',
      location: 'Pune, India',
      seniority: 'Mid-level',
      workMode: 'Hybrid',
      currency: 'INR',
    },
  },
  {
    label: 'Software Engineer in Austin, Texas',
    values: {
      role: 'Software Engineer',
      location: 'Austin, Texas',
      seniority: 'Senior',
      workMode: 'Remote',
      currency: 'USD',
    },
  },
];

export function composeHiringRequest(values: NewResearchFormValues): string {
  const role = values.role.trim();
  const location = values.location.trim();
  const rolePhrase = values.seniority ? `${values.seniority} ${role}` : role;

  const extras: string[] = [];
  if (values.workMode) extras.push(values.workMode);
  if (values.currency) extras.push(`${values.currency} compensation`);

  const suffix = extras.length > 0 ? ` (${extras.join(', ')})` : '';
  return `Find ${rolePhrase} jobs in ${location}${suffix}.`;
}

export function NewResearchForm({
  onSubmitRequest,
  isSubmitting,
  apiError,
  backendOnline,
}: NewResearchFormProps) {
  const [values, setValues] = useState<NewResearchFormValues>({
    role: '',
    location: '',
    seniority: '',
    workMode: '',
    currency: '',
  });
  const [fieldErrors, setFieldErrors] = useState<{ role?: string; location?: string }>({});

  const previewRequest = useMemo(() => {
    if (!values.role.trim() || !values.location.trim()) {
      return '';
    }
    return composeHiringRequest(values);
  }, [values]);

  const validate = (): boolean => {
    const nextErrors: { role?: string; location?: string } = {};
    if (values.role.trim().length < 2) {
      nextErrors.role = 'Please enter a target job role (at least 2 characters).';
    }
    if (values.location.trim().length < 2) {
      nextErrors.location = 'Please enter a target location (at least 2 characters).';
    }
    setFieldErrors(nextErrors);
    return Object.keys(nextErrors).length === 0;
  };

  const handleSubmit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (isSubmitting) return;
    if (!validate()) return;
    await onSubmitRequest(composeHiringRequest(values));
  };

  const applyPreset = (preset: ExamplePreset) => {
    setValues(preset.values);
    setFieldErrors({});
  };

  return (
    <form onSubmit={(e) => void handleSubmit(e)} noValidate className="space-y-5">
      {/* Example presets */}
      <div className="space-y-2">
        <div className="flex items-center gap-1.5 text-xs font-medium text-slate-600">
          <Sparkles className="h-3.5 w-3.5 text-indigo-600" />
          <span>Quick-fill examples</span>
        </div>
        <div className="flex flex-wrap gap-2">
          {EXAMPLE_PRESETS.map((preset) => (
            <button
              key={preset.label}
              type="button"
              disabled={isSubmitting}
              onClick={() => applyPreset(preset)}
              className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:border-indigo-300 hover:bg-indigo-50/70 disabled:opacity-50"
            >
              {preset.label}
            </button>
          ))}
        </div>
      </div>

      {/* Primary required fields */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <div>
          <label
            htmlFor="research-role"
            className="block text-xs font-medium text-slate-700"
          >
            Job Role <span className="text-rose-600">*</span>
          </label>
          <input
            id="research-role"
            name="role"
            type="text"
            required
            disabled={isSubmitting}
            value={values.role}
            onChange={(e) => {
              setValues((prev) => ({ ...prev, role: e.target.value }));
              if (fieldErrors.role) setFieldErrors((prev) => ({ ...prev, role: undefined }));
            }}
            placeholder="e.g., Data Analyst"
            aria-invalid={Boolean(fieldErrors.role)}
            className={`mt-1.5 w-full rounded-lg border bg-white px-3.5 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 ${
              fieldErrors.role
                ? 'border-rose-300 focus:border-rose-500 focus:ring-rose-500/20'
                : 'border-slate-300 focus:border-indigo-500 focus:ring-indigo-500/20'
            }`}
          />
          {fieldErrors.role ? (
            <p className="mt-1 text-xs text-rose-600">{fieldErrors.role}</p>
          ) : (
            <p className="mt-1 text-[11px] text-slate-500">
              Primary role title to scout in the market.
            </p>
          )}
        </div>

        <div>
          <label
            htmlFor="research-location"
            className="block text-xs font-medium text-slate-700"
          >
            Location <span className="text-rose-600">*</span>
          </label>
          <input
            id="research-location"
            name="location"
            type="text"
            required
            disabled={isSubmitting}
            value={values.location}
            onChange={(e) => {
              setValues((prev) => ({ ...prev, location: e.target.value }));
              if (fieldErrors.location) {
                setFieldErrors((prev) => ({ ...prev, location: undefined }));
              }
            }}
            placeholder="e.g., Bangalore, India"
            aria-invalid={Boolean(fieldErrors.location)}
            className={`mt-1.5 w-full rounded-lg border bg-white px-3.5 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 ${
              fieldErrors.location
                ? 'border-rose-300 focus:border-rose-500 focus:ring-rose-500/20'
                : 'border-slate-300 focus:border-indigo-500 focus:ring-indigo-500/20'
            }`}
          />
          {fieldErrors.location ? (
            <p className="mt-1 text-xs text-rose-600">{fieldErrors.location}</p>
          ) : (
            <p className="mt-1 text-[11px] text-slate-500">
              City, state/country, or Worldwide for remote searches.
            </p>
          )}
        </div>
      </div>

      {/* Optional selectors */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <div>
          <label
            htmlFor="research-seniority"
            className="block text-xs font-medium text-slate-700"
          >
            Seniority
          </label>
          <select
            id="research-seniority"
            name="seniority"
            disabled={isSubmitting}
            value={values.seniority}
            onChange={(e) => setValues((prev) => ({ ...prev, seniority: e.target.value }))}
            className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
          >
            {SENIORITY_OPTIONS.map((opt) => (
              <option key={opt || 'any'} value={opt}>
                {opt || 'Any / Not specified'}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label
            htmlFor="research-work-mode"
            className="block text-xs font-medium text-slate-700"
          >
            Work Mode
          </label>
          <select
            id="research-work-mode"
            name="workMode"
            disabled={isSubmitting}
            value={values.workMode}
            onChange={(e) => setValues((prev) => ({ ...prev, workMode: e.target.value }))}
            className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
          >
            {WORK_MODE_OPTIONS.map((opt) => (
              <option key={opt || 'any'} value={opt}>
                {opt || 'Any / Not specified'}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label
            htmlFor="research-currency"
            className="block text-xs font-medium text-slate-700"
          >
            Currency
          </label>
          <select
            id="research-currency"
            name="currency"
            disabled={isSubmitting}
            value={values.currency}
            onChange={(e) => setValues((prev) => ({ ...prev, currency: e.target.value }))}
            className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-500/20"
          >
            {CURRENCY_OPTIONS.map((opt) => (
              <option key={opt || 'any'} value={opt}>
                {opt || 'Any / Not specified'}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Request preview */}
      {previewRequest && (
        <div className="rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5">
          <p className="text-[11px] font-medium uppercase tracking-wide text-slate-500">
            Request sent to POST /api/research
          </p>
          <p className="mt-1 text-xs text-slate-800">{previewRequest}</p>
        </div>
      )}

      {/* API Error display */}
      {apiError && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-3 text-xs text-rose-800"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
          <span>{apiError}</span>
        </div>
      )}

      {/* Footer / Submit */}
      <div className="flex flex-col justify-between gap-3 border-t border-slate-200 pt-4 sm:flex-row sm:items-center">
        <p className="text-xs text-slate-500">
          {backendOnline
            ? 'Connected to FastAPI backend. Execution will pause for review before querying providers.'
            : 'Backend appears offline. Submitting will attempt to reach the configured API.'}
        </p>

        <button
          type="submit"
          disabled={isSubmitting}
          className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white shadow-xs transition-colors hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {isSubmitting ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              <span>Starting Research...</span>
            </>
          ) : (
            <>
              <Search className="h-4 w-4" />
              <span>Start Research</span>
            </>
          )}
        </button>
      </div>
    </form>
  );
}
