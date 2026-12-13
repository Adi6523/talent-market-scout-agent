import { AlertCircle, HelpCircle, Loader2, Send } from 'lucide-react';
import { useEffect, useState } from 'react';
import type { ClarificationInterruptPayload } from '../../types/api';

interface ClarificationFormProps {
  interrupt: ClarificationInterruptPayload;
  clarificationRound: number;
  isSubmitting: boolean;
  apiError: string | null;
  onSubmitAnswers: (answers: Record<string, string>) => Promise<void>;
}

export function ClarificationForm({
  interrupt,
  clarificationRound,
  isSubmitting,
  apiError,
  onSubmitAnswers,
}: ClarificationFormProps) {
  const questions = interrupt.questions ?? [];
  const reasons = interrupt.ambiguity_reasons ?? [];
  const currentDetails = interrupt.current_details;

  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});

  useEffect(() => {
    const initial: Record<string, string> = {};
    for (const q of questions) {
      initial[q] = '';
    }
    setAnswers(initial);
    setFieldErrors({});
  }, [questions.join('||')]);

  const validate = (): boolean => {
    const nextErrors: Record<string, string> = {};
    for (const q of questions) {
      if (!(answers[q] ?? '').trim()) {
        nextErrors[q] = 'Please provide an answer to continue.';
      }
    }
    setFieldErrors(nextErrors);
    return Object.keys(nextErrors).length === 0;
  };

  const handleSubmit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (isSubmitting) return;
    if (!validate()) return;

    const cleaned: Record<string, string> = {};
    for (const q of questions) {
      cleaned[q] = (answers[q] ?? '').trim();
    }
    await onSubmitAnswers(cleaned);
  };

  return (
    <section className="rounded-xl border border-amber-200 bg-amber-50/70 p-6 shadow-2xs">
      <div className="flex items-start gap-3">
        <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-amber-100 text-amber-700">
          <HelpCircle className="h-5 w-5" />
        </div>
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-base font-semibold text-amber-950">
              Clarification Required
            </h3>
            {clarificationRound > 0 && (
              <span className="rounded-full border border-amber-300 bg-white px-2.5 py-0.5 text-[11px] font-medium text-amber-800">
                Round {clarificationRound}
              </span>
            )}
          </div>
          <p className="text-xs text-amber-900">
            The agent paused execution because key hiring details need
            clarification before generating a search plan.
          </p>
        </div>
      </div>

      {reasons.length > 0 && (
        <div className="mt-4 rounded-lg border border-amber-200 bg-white/80 p-3.5">
          <p className="text-xs font-semibold text-slate-800">
            Why more information is needed
          </p>
          <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-slate-700">
            {reasons.map((reason) => (
              <li key={reason}>{reason}</li>
            ))}
          </ul>
          {currentDetails &&
            (currentDetails.role ||
              currentDetails.location ||
              currentDetails.seniority) && (
              <p className="mt-2 border-t border-slate-200 pt-2 text-[11px] text-slate-500">
                Current extracted details:{' '}
                {[
                  currentDetails.role && `Role: ${currentDetails.role}`,
                  currentDetails.location &&
                    `Location: ${currentDetails.location}`,
                  currentDetails.seniority &&
                    `Seniority: ${currentDetails.seniority}`,
                ]
                  .filter(Boolean)
                  .join(' · ')}
              </p>
            )}
        </div>
      )}

      <form
        onSubmit={(e) => void handleSubmit(e)}
        noValidate
        className="mt-5 space-y-4"
      >
        {questions.map((question, idx) => {
          const inputId = `clarify-q-${idx}`;
          const hasError = Boolean(fieldErrors[question]);
          return (
            <div
              key={question}
              className="rounded-lg border border-amber-200 bg-white p-4 shadow-2xs"
            >
              <label
                htmlFor={inputId}
                className="block text-sm font-medium text-slate-900"
              >
                <span className="mr-1.5 text-xs font-semibold text-amber-700">
                  Q{idx + 1}.
                </span>
                {question} <span className="text-rose-600">*</span>
              </label>
              <input
                id={inputId}
                type="text"
                required
                disabled={isSubmitting}
                value={answers[question] ?? ''}
                onChange={(e) => {
                  const val = e.target.value;
                  setAnswers((prev) => ({ ...prev, [question]: val }));
                  if (fieldErrors[question]) {
                    setFieldErrors((prev) => {
                      const next = { ...prev };
                      delete next[question];
                      return next;
                    });
                  }
                }}
                placeholder="Enter your answer..."
                aria-invalid={hasError}
                className={`mt-2 w-full rounded-lg border bg-white px-3.5 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 ${
                  hasError
                    ? 'border-rose-300 focus:border-rose-500 focus:ring-rose-500/20'
                    : 'border-slate-300 focus:border-indigo-500 focus:ring-indigo-500/20'
                }`}
              />
              {hasError && (
                <p className="mt-1 text-xs text-rose-600">
                  {fieldErrors[question]}
                </p>
              )}
            </div>
          );
        })}

        {apiError && (
          <div
            role="alert"
            className="flex items-start gap-2.5 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-3 text-xs text-rose-800"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
            <span>{apiError}</span>
          </div>
        )}

        <div className="flex flex-col justify-between gap-3 pt-1 sm:flex-row sm:items-center">
          <p className="text-xs text-amber-900/90">
            Submitting resumes the same LangGraph session without starting over.
          </p>
          <button
            type="submit"
            disabled={isSubmitting || questions.length === 0}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white shadow-xs transition-colors hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {isSubmitting ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>Resuming Session...</span>
              </>
            ) : (
              <>
                <Send className="h-4 w-4" />
                <span>Submit Clarification</span>
              </>
            )}
          </button>
        </div>
      </form>
    </section>
  );
}
