import {
  AlertCircle,
  AlertTriangle,
  Award,
  BarChart3,
  Briefcase,
  CheckCircle2,
  DollarSign,
  Download,
  FileJson,
  FileText,
  Globe2,
  Info,
  Lightbulb,
  Loader2,
  ShieldCheck,
  TrendingUp,
} from 'lucide-react';
import { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { apiClient, ApiError } from '../../api/client';
import type {
  ConfidenceLevel,
  HiringOutlook,
  MarketBriefReportResponse,
} from '../../types/api';

interface MarketBriefDashboardProps {
  researchId: string;
  role: string | null;
  location: string | null;
  report: MarketBriefReportResponse;
}

const GEO_LABELS: Record<string, string> = {
  local_city: 'Local City',
  other_country: 'Other Country',
  country_remote: 'Country-Eligible Remote',
  worldwide_remote: 'Worldwide Remote',
  unknown: 'Unknown Location',
};

const GEO_COLORS = ['#4f46e5', '#0ea5e9', '#10b981', '#f59e0b', '#94a3b8'];

const OUTLOOK_STYLES: Record<HiringOutlook, string> = {
  Favourable: 'border-emerald-200 bg-emerald-50 text-emerald-800',
  Competitive: 'border-indigo-200 bg-indigo-50 text-indigo-800',
  'Hard to fill': 'border-amber-200 bg-amber-50 text-amber-800',
};

const CONFIDENCE_STYLES: Record<ConfidenceLevel, string> = {
  High: 'border-emerald-200 bg-emerald-50 text-emerald-700',
  Medium: 'border-indigo-200 bg-indigo-50 text-indigo-700',
  Low: 'border-amber-200 bg-amber-50 text-amber-700',
};

function formatCurrencyValue(
  value: number | null | undefined,
  currency: string | null | undefined
): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return '—';
  }
  const formatted = new Intl.NumberFormat('en-US', {
    maximumFractionDigits: 0,
  }).format(value);
  return currency ? `${currency} ${formatted}` : formatted;
}

export function MarketBriefDashboard({
  researchId,
  role,
  location,
  report,
}: MarketBriefDashboardProps) {
  const [downloadingFormat, setDownloadingFormat] = useState<
    'json' | 'markdown' | null
  >(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  const handleDownload = async (format: 'json' | 'markdown') => {
    if (downloadingFormat) return;
    setDownloadingFormat(format);
    setDownloadError(null);
    try {
      const { blob, filename } = await apiClient.downloadReport(
        researchId,
        format
      );
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = filename;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setDownloadError(
        err instanceof ApiError
          ? err.detail
          : `Failed to download ${format.toUpperCase()} report.`
      );
    } finally {
      setDownloadingFormat(null);
    }
  };

  if (report.report_status !== 'generated' || !report.market_brief) {
    return (
      <section className="rounded-xl border border-amber-200 bg-amber-50/70 p-6">
        <div className="flex items-start gap-3">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" />
          <div className="space-y-2">
            <h3 className="text-base font-semibold text-amber-950">
              Market Brief Not Generated
            </h3>
            <p className="text-xs text-amber-900">
              Status: <span className="font-medium">{report.report_status}</span>.
              No validated Market Brief was produced for this session (for
              example, zero geographically relevant postings were retrieved).
            </p>
            {report.limitations.length > 0 && (
              <ul className="list-disc space-y-1 pl-4 text-xs text-amber-900">
                {report.limitations.map((lim, idx) => (
                  <li key={`${idx}-${lim}`}>{lim}</li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </section>
    );
  }

  const brief = report.market_brief;
  const analytics = report.market_analytics;
  const demand = analytics?.demand;
  const comp = analytics?.compensation;
  const skills = analytics?.skills;
  const runNotes = brief.run_notes;

  const geoEntries = Object.entries(
    demand?.geographic_breakdown ?? runNotes.geographic_breakdown ?? {}
  ).map(([key, count]) => ({
    key,
    name: GEO_LABELS[key] ?? key,
    value: count,
  }));

  const skillsData = (skills?.top_skills ?? []).slice(0, 10);
  const topEmployers = demand?.top_employers ?? [];
  const providerCoverageEntries = Object.entries(
    runNotes.provider_coverage ?? {}
  );
  const sourceCountsEntries = Object.entries(
    runNotes.source_posting_counts ?? {}
  );

  return (
    <div className="space-y-6">
      {/* Zero-postings Insufficient Evidence Banner */}
      {runNotes.postings_analysed === 0 && (
        <div
          role="status"
          className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3.5 text-xs text-amber-900"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
          <div>
            <p className="font-semibold">
              Insufficient Evidence — Zero Relevant Postings Retrieved
            </p>
            <p className="mt-0.5">
              No reliable local demand, salary, or skills conclusions can be
              drawn from this search. Review the Run Notes below for excluded
              postings and skipped providers.
            </p>
          </div>
        </div>
      )}

      {/* Fallback Banner if deterministic_fallback */}
      {report.generation_method === 'deterministic_fallback' &&
        runNotes.postings_analysed > 0 && (
        <div
          role="status"
          className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3.5 text-xs text-amber-900"
        >
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
          <div>
            <p className="font-semibold">
              AI summary unavailable; rule-based report generated.
            </p>
            <p className="mt-0.5">
              Verified Python analytics were used directly without fabricated
              insights.
            </p>
          </div>
        </div>
      )}

      {/* A. Executive Summary & Export Header */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-2xs">
        <div className="flex flex-col justify-between gap-4 border-b border-slate-200 pb-5 lg:flex-row lg:items-start">
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="rounded-full border border-indigo-200 bg-indigo-50 px-2.5 py-0.5 text-[11px] font-semibold text-indigo-700">
                Market Brief
              </span>
              <span className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-0.5 text-[11px] font-medium text-slate-700">
                Method:{' '}
                {report.generation_method === 'deterministic_fallback'
                  ? 'Deterministic Fallback'
                  : 'Gemini AI + Verified Analytics'}
              </span>
            </div>
            <h2 className="text-xl font-semibold text-slate-900">
              {brief.recommendations.suggested_job_title ||
                role ||
                'Talent Market Brief'}
              {location ? ` — ${location}` : ''}
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={downloadingFormat !== null}
              onClick={() => void handleDownload('json')}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
            >
              {downloadingFormat === 'json' ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <FileJson className="h-3.5 w-3.5 text-indigo-600" />
              )}
              <span>Download JSON</span>
            </button>

            <button
              type="button"
              disabled={downloadingFormat !== null}
              onClick={() => void handleDownload('markdown')}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-medium text-white shadow-xs hover:bg-indigo-700 disabled:opacity-60"
            >
              {downloadingFormat === 'markdown' ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Download className="h-3.5 w-3.5" />
              )}
              <span>Download Markdown</span>
            </button>
          </div>
        </div>

        {downloadError && (
          <div
            role="alert"
            className="mt-4 flex items-center gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-800"
          >
            <AlertCircle className="h-4 w-4 shrink-0 text-rose-600" />
            <span>{downloadError}</span>
          </div>
        )}

        <div className="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-3">
          <div className="lg:col-span-2">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
              Executive Summary
            </h3>
            <p className="mt-2 text-sm leading-relaxed text-slate-800">
              {brief.executive_summary}
            </p>
          </div>

          {/* H. Hiring Outlook */}
          <div
            className={`rounded-xl border p-4 ${
              brief.outlook_basis === 'insufficient_evidence'
                ? 'border-amber-200 bg-amber-50/70 text-amber-950'
                : OUTLOOK_STYLES[brief.hiring_outlook]
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold uppercase tracking-wide">
                Hiring Outlook
              </span>
              <TrendingUp className="h-4 w-4" />
            </div>
            <div className="mt-2 flex flex-wrap items-center gap-2">
              <p className="text-lg font-bold">
                {runNotes.postings_analysed === 0
                  ? 'Insufficient Evidence'
                  : brief.hiring_outlook}
              </p>
              {brief.outlook_basis === 'insufficient_evidence' && (
                <span className="rounded-full border border-amber-300 bg-white px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-amber-800">
                  {runNotes.postings_analysed === 0
                    ? `Schema outlook: ${brief.hiring_outlook}`
                    : 'Insufficient Evidence'}
                </span>
              )}
            </div>
            <p className="mt-1.5 text-xs leading-relaxed opacity-90">
              {brief.hiring_outlook_reason}
            </p>
          </div>
        </div>
      </section>

      {/* B. Demand Analysis KPIs */}
      <section className="space-y-4">
        <div className="flex items-center gap-2">
          <BarChart3 className="h-4 w-4 text-indigo-600" />
          <h3 className="text-sm font-semibold text-slate-900">
            Demand & Volume Analysis
          </h3>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
            <p className="text-xs font-medium text-slate-500">
              Postings Analysed (Unique)
            </p>
            <p className="mt-2 text-2xl font-semibold text-slate-900">
              {demand?.unique_postings ?? runNotes.postings_analysed}
            </p>
            <p className="mt-1 text-[11px] text-slate-500">
              Sample retrieved (not total market demand)
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
            <p className="text-xs font-medium text-slate-500">
              Total Analyzed (Pre-Dedup)
            </p>
            <p className="mt-2 text-2xl font-semibold text-slate-900">
              {demand?.total_analyzed_postings ?? runNotes.postings_analysed}
            </p>
            <p className="mt-1 text-[11px] text-slate-500">
              Duplicates excluded: {demand?.duplicate_excluded_count ?? 0}
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
            <p className="text-xs font-medium text-slate-500">
              Salary Disclosure (Sample)
            </p>
            <p className="mt-2 text-2xl font-semibold text-slate-900">
              {comp ? `${comp.salary_disclosure_percentage}%` : '—'}
            </p>
            <p className="mt-1 text-[11px] text-slate-500">
              {comp
                ? `${comp.disclosed_count} employer-disclosed posting(s)`
                : 'Analytics unavailable'}
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
            <p className="text-xs font-medium text-slate-500">
              Active Sources
            </p>
            <p className="mt-2 text-2xl font-semibold text-slate-900">
              {sourceCountsEntries.length}
            </p>
            <p className="mt-1 truncate text-[11px] text-slate-500">
              {sourceCountsEntries.map(([s, c]) => `${s} (${c})`).join(', ') ||
                'None'}
            </p>
          </div>
        </div>

        {/* Top Employers & Provider Coverage */}
        {(topEmployers.length > 0 || providerCoverageEntries.length > 0) && (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {topEmployers.length > 0 && (
              <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-2xs">
                <div className="border-b border-slate-200 px-4 py-3">
                  <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Top Hiring Employers (Sample)
                  </h4>
                </div>
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-slate-500">
                    <tr>
                      <th className="px-4 py-2.5 font-medium">Employer</th>
                      <th className="px-4 py-2.5 text-right font-medium">
                        Postings
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {topEmployers.slice(0, 8).map((emp) => (
                      <tr key={emp.employer}>
                        <td className="px-4 py-2.5 font-medium text-slate-800">
                          {emp.employer}
                        </td>
                        <td className="px-4 py-2.5 text-right text-slate-600">
                          {emp.count}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {providerCoverageEntries.length > 0 && (
              <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-2xs">
                <div className="border-b border-slate-200 px-4 py-3">
                  <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Provider Coverage Breakdown
                  </h4>
                </div>
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-slate-500">
                    <tr>
                      <th className="px-4 py-2.5 font-medium">Provider</th>
                      <th className="px-4 py-2.5 text-right font-medium">Raw</th>
                      <th className="px-4 py-2.5 text-right font-medium">
                        Relevant
                      </th>
                      <th className="px-4 py-2.5 text-right font-medium">
                        Retained
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {providerCoverageEntries.map(([prov, stats]) => (
                      <tr key={prov}>
                        <td className="px-4 py-2.5 font-mono font-medium text-slate-800">
                          {prov}
                          {prov === 'yubhub' && (
                            <a
                              href="https://yubhub.co"
                              target="_blank"
                              rel="noreferrer"
                              className="mt-0.5 block font-sans text-[11px] font-normal text-indigo-600 hover:underline"
                            >
                              Data by YubHub (https://yubhub.co)
                            </a>
                          )}
                        </td>
                        <td className="px-4 py-2.5 text-right text-slate-600">
                          {stats.raw_results ?? 0}
                        </td>
                        <td className="px-4 py-2.5 text-right text-slate-600">
                          {stats.relevant_results ?? 0}
                        </td>
                        <td className="px-4 py-2.5 text-right font-medium text-slate-900">
                          {stats.retained_results ?? 0}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </section>

      {/* C. Compensation Analysis */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-2xs">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
          <div className="flex items-center gap-2">
            <DollarSign className="h-4 w-4 text-indigo-600" />
            <h3 className="text-sm font-semibold text-slate-900">
              {comp &&
              comp.status === 'available' &&
              (comp.unique_postings < 5 || comp.disclosed_count < 5)
                ? 'Compensation Analysis (Sample Observations — Small Sample)'
                : 'Compensation Analysis (Employer-Disclosed)'}
            </h3>
          </div>
          {comp && (
            <span className="text-xs text-slate-500">
              Sample disclosure: {comp.salary_disclosure_percentage}% (
              {comp.disclosed_count} disclosed / {comp.unique_postings} unique)
            </span>
          )}
        </div>

        {!comp || comp.status === 'unavailable' ? (
          <div className="mt-4 rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs text-slate-700">
            <p className="font-semibold text-slate-900">
              Insufficient salary data
            </p>
            <p className="mt-1">
              {comp?.unavailable_reason ??
                'Employer-disclosed structured salary information was not available in the retrieved sample.'}
            </p>
          </div>
        ) : (
          <div className="mt-4 space-y-3">
            {(comp.unique_postings < 5 || comp.disclosed_count < 5) && (
              <div
                role="status"
                className="flex items-start gap-2.5 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-900"
              >
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                <span>
                  Small sample warning: Only {comp.disclosed_count} disclosed
                  salary posting(s) across {comp.unique_postings} unique
                  posting(s). Treat these figures as sample observations, not a
                  reliable market-wide salary benchmark.
                </span>
              </div>
            )}
            <p className="text-xs text-slate-600">
              Verified {comp.salary_period ?? 'annual'} compensation in{' '}
              <span className="font-semibold text-slate-800">
                {comp.currency ?? 'UNSPECIFIED'}
              </span>{' '}
              across {comp.disclosed_count} employer-disclosed posting(s).
            </p>
            {comp.disclosed_count < 5 ? (
              <dl className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                  <dt className="text-[11px] text-slate-500">
                    Observed Minimum (Sample)
                  </dt>
                  <dd className="mt-1 text-sm font-semibold text-slate-900">
                    {formatCurrencyValue(comp.minimum_salary, comp.currency)}
                  </dd>
                </div>
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                  <dt className="text-[11px] text-slate-500">
                    Observed Maximum (Sample)
                  </dt>
                  <dd className="mt-1 text-sm font-semibold text-slate-900">
                    {formatCurrencyValue(comp.maximum_salary, comp.currency)}
                  </dd>
                </div>
              </dl>
            ) : (
              <dl className="grid grid-cols-2 gap-3 sm:grid-cols-5">
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                  <dt className="text-[11px] text-slate-500">Minimum</dt>
                  <dd className="mt-1 text-sm font-semibold text-slate-900">
                    {formatCurrencyValue(comp.minimum_salary, comp.currency)}
                  </dd>
                </div>
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                  <dt className="text-[11px] text-slate-500">25th Percentile</dt>
                  <dd className="mt-1 text-sm font-semibold text-slate-900">
                    {formatCurrencyValue(comp.percentile_25, comp.currency)}
                  </dd>
                </div>
                <div className="rounded-lg border border-indigo-200 bg-indigo-50/70 p-3">
                  <dt className="text-[11px] font-medium text-indigo-700">
                    Median
                  </dt>
                  <dd className="mt-1 text-sm font-bold text-indigo-950">
                    {formatCurrencyValue(comp.median_salary, comp.currency)}
                  </dd>
                </div>
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                  <dt className="text-[11px] text-slate-500">75th Percentile</dt>
                  <dd className="mt-1 text-sm font-semibold text-slate-900">
                    {formatCurrencyValue(comp.percentile_75, comp.currency)}
                  </dd>
                </div>
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                  <dt className="text-[11px] text-slate-500">Maximum</dt>
                  <dd className="mt-1 text-sm font-semibold text-slate-900">
                    {formatCurrencyValue(comp.maximum_salary, comp.currency)}
                  </dd>
                </div>
              </dl>
            )}
          </div>
        )}

        {/* Separate Predicted Salary Cohort */}
        {comp && comp.predicted_count > 0 && (
          <div className="mt-4 rounded-lg border border-amber-200 bg-amber-50/60 p-4">
            <p className="text-xs font-semibold text-amber-950">
              Algorithmically Predicted Salaries ({comp.predicted_count}{' '}
              posting(s) — Reported Separately)
            </p>
            <p className="mt-0.5 text-[11px] text-amber-900">
              Excluded from employer-disclosed statistics and disclosure
              percentage above.
            </p>
            <div className="mt-2.5 grid grid-cols-1 gap-2 text-xs text-slate-800 sm:grid-cols-3">
              <div>
                <span className="text-slate-500">Predicted Min: </span>
                <span className="font-medium">
                  {formatCurrencyValue(
                    comp.predicted_minimum_salary,
                    comp.predicted_currency
                  )}
                </span>
              </div>
              <div>
                <span className="text-slate-500">Predicted Median: </span>
                <span className="font-medium">
                  {formatCurrencyValue(
                    comp.predicted_median_salary,
                    comp.predicted_currency
                  )}
                </span>
              </div>
              <div>
                <span className="text-slate-500">Predicted Max: </span>
                <span className="font-medium">
                  {formatCurrencyValue(
                    comp.predicted_maximum_salary,
                    comp.predicted_currency
                  )}
                </span>
              </div>
            </div>
          </div>
        )}
      </section>

      {/* D. Skills Analysis & E. Geographic Analysis Charts */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Skills Bar Chart */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-2xs">
          <div className="flex items-center justify-between border-b border-slate-200 pb-3">
            <div className="flex items-center gap-2">
              <Award className="h-4 w-4 text-indigo-600" />
              <h3 className="text-sm font-semibold text-slate-900">
                Top Requested Skills
              </h3>
            </div>
            {skills && (
              <span className="text-[11px] text-slate-500">
                {skills.postings_with_skills} of {skills.unique_postings}{' '}
                postings
              </span>
            )}
          </div>

          {skillsData.length === 0 ? (
            <p className="py-12 text-center text-xs text-slate-500">
              {runNotes.postings_analysed === 0
                ? 'Skills analysis is unavailable due to insufficient evidence.'
                : 'No skills extracted from the retrieved postings.'}
            </p>
          ) : (
            <div className="mt-4 h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={skillsData}
                  layout="vertical"
                  margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" allowDecimals={false} tick={{ fontSize: 11 }} />
                  <YAxis
                    type="category"
                    dataKey="skill"
                    width={110}
                    tick={{ fontSize: 11 }}
                  />
                  <Tooltip
                    formatter={(value) => [`${value ?? 0} postings`, 'Count']}
                  />
                  <Bar dataKey="count" fill="#4f46e5" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}

          {skills?.skill_provenance &&
            Object.keys(skills.skill_provenance).length > 0 && (
              <p className="mt-3 border-t border-slate-200 pt-3 text-[11px] text-slate-500">
                Skill provenance:{' '}
                {Object.entries(skills.skill_provenance)
                  .map(([k, v]) => `${k.replace(/_/g, ' ')}: ${v}`)
                  .join(' · ')}
              </p>
            )}
        </div>

        {/* Geographic Pie Chart */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-2xs">
          <div className="flex items-center justify-between border-b border-slate-200 pb-3">
            <div className="flex items-center gap-2">
              <Globe2 className="h-4 w-4 text-indigo-600" />
              <h3 className="text-sm font-semibold text-slate-900">
                Geographic Distribution
              </h3>
            </div>
            <span className="text-[11px] text-slate-500">
              Local vs Remote segments
            </span>
          </div>

          {geoEntries.length === 0 ? (
            <p className="py-12 text-center text-xs text-slate-500">
              No geographic breakdown recorded.
            </p>
          ) : (
            <div className="mt-4 space-y-3">
              <div className="h-60 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={geoEntries}
                      dataKey="value"
                      nameKey="name"
                      cx="50%"
                      cy="48%"
                      innerRadius={48}
                      outerRadius={80}
                      paddingAngle={2}
                    >
                      {geoEntries.map((entry, idx) => (
                        <Cell
                          key={entry.key}
                          fill={GEO_COLORS[idx % GEO_COLORS.length]}
                        />
                      ))}
                    </Pie>
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                  </PieChart>
                </ResponsiveContainer>
              </div>
              <div className="grid grid-cols-2 gap-2 border-t border-slate-200 pt-3 text-xs">
                {geoEntries.map((entry) => (
                  <div
                    key={entry.key}
                    className="flex items-center justify-between rounded-md bg-slate-50 px-2.5 py-1.5"
                  >
                    <span className="text-slate-600">{entry.name}</span>
                    <span className="font-semibold text-slate-900">
                      {entry.value}
                    </span>
                  </div>
                ))}
              </div>
              {(demand?.geographic_breakdown?.local_city ?? 0) === 0 &&
                ((demand?.geographic_breakdown?.worldwide_remote ?? 0) > 0 ||
                  (demand?.geographic_breakdown?.country_remote ?? 0) > 0) && (
                  <p className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-[11px] text-slate-600">
                    No locally based postings were found for the target city;
                    retained postings are remote/non-local opportunities.
                  </p>
                )}
            </div>
          )}
        </div>
      </section>

      {/* F. Market Insights */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-2xs">
        <div className="flex items-center gap-2 border-b border-slate-200 pb-3">
          <Lightbulb className="h-4 w-4 text-indigo-600" />
          <h3 className="text-sm font-semibold text-slate-900">
            Evidence-Backed Market Insights
          </h3>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
          {brief.key_insights.map((item, idx) => (
            <div
              key={`${idx}-${item.insight}`}
              className="flex flex-col justify-between rounded-lg border border-slate-200 bg-slate-50/70 p-4"
            >
              <div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span
                    className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${
                      CONFIDENCE_STYLES[item.confidence]
                    }`}
                  >
                    {item.confidence} Confidence
                  </span>
                  <span className="font-mono text-[11px] text-slate-500">
                    {item.metric_source} · {item.supporting_posting_count}{' '}
                    posting(s)
                  </span>
                </div>
                <p className="mt-2.5 text-sm font-medium text-slate-900">
                  {item.insight}
                </p>
              </div>
              <p className="mt-2 border-t border-slate-200 pt-2 text-xs text-slate-600">
                <span className="font-medium text-slate-700">Evidence: </span>
                {item.evidence}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* G. Recommendations */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-2xs">
        <div className="flex items-center gap-2 border-b border-slate-200 pb-3">
          <Briefcase className="h-4 w-4 text-indigo-600" />
          <h3 className="text-sm font-semibold text-slate-900">
            Recruitment Recommendations
          </h3>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-3">
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
            <p className="text-xs font-medium text-slate-500">
              Recommended Job Title
            </p>
            <p className="mt-1.5 text-sm font-semibold text-slate-900">
              {brief.recommendations.suggested_job_title}
            </p>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
            <p className="text-xs font-medium text-slate-500">
              Recommended Salary Band
            </p>
            <p className="mt-1.5 text-sm font-semibold text-slate-900">
              {brief.recommendations.salary_band ??
                'Insufficient salary data (not fabricated)'}
            </p>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
            <p className="text-xs font-medium text-slate-500">
              Priority Skills
            </p>
            <div className="mt-2 flex flex-wrap gap-1.5">
              {brief.recommendations.top_skills.length > 0 ? (
                brief.recommendations.top_skills.map((skill) => (
                  <span
                    key={skill}
                    className="rounded-md border border-indigo-200 bg-white px-2 py-0.5 text-xs font-medium text-indigo-700"
                  >
                    {skill}
                  </span>
                ))
              ) : (
                <span className="text-xs text-slate-500">None identified</span>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* I. Run Notes & Data Limitations */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-2xs">
        <div className="flex items-center gap-2 border-b border-slate-200 pb-3">
          <ShieldCheck className="h-4 w-4 text-indigo-600" />
          <h3 className="text-sm font-semibold text-slate-900">
            Run Notes, Assumptions & Limitations
          </h3>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div>
            <h4 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
              <span>Methodology Assumptions</span>
            </h4>
            <ul className="mt-2 list-disc space-y-1.5 pl-4 text-xs text-slate-700">
              {runNotes.assumptions.map((a, idx) => (
                <li key={`${idx}-${a}`}>{a}</li>
              ))}
            </ul>
          </div>

          <div>
            <h4 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
              <FileText className="h-3.5 w-3.5 text-amber-600" />
              <span>Relevant Limitations</span>
            </h4>
            {runNotes.relevant_limitations.length === 0 ? (
              <p className="mt-2 text-xs text-slate-500">
                No additional limitations recorded.
              </p>
            ) : (
              <ul className="mt-2 list-disc space-y-1.5 pl-4 text-xs text-slate-700">
                {runNotes.relevant_limitations.map((lim, idx) => (
                  <li key={`${idx}-${lim}`}>{lim}</li>
                ))}
              </ul>
            )}
          </div>
        </div>

        {(runNotes.search_outcome_breakdown ||
          (runNotes.providers_skipped &&
            Object.keys(runNotes.providers_skipped).length > 0) ||
          (runNotes.rejection_reasons &&
            runNotes.rejection_reasons.length > 0)) && (
          <div className="mt-6 grid grid-cols-1 gap-6 border-t border-slate-200 pt-5 lg:grid-cols-2">
            {runNotes.providers_skipped &&
              Object.keys(runNotes.providers_skipped).length > 0 && (
                <div>
                  <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Skipped Providers
                  </h4>
                  <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-slate-700">
                    {Object.entries(runNotes.providers_skipped).map(
                      ([prov, reason]) => (
                        <li key={prov}>
                          <span className="font-mono font-medium">{prov}</span>
                          : {reason}
                        </li>
                      )
                    )}
                  </ul>
                </div>
              )}

            {runNotes.rejection_reasons &&
              runNotes.rejection_reasons.length > 0 && (
                <div>
                  <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Excluded Postings ({runNotes.rejection_reasons.length})
                  </h4>
                  <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-slate-700">
                    {runNotes.rejection_reasons.slice(0, 8).map((item, idx) => (
                      <li key={`${idx}-${item.title}`}>
                        <span className="font-medium">[{item.provider}] {item.title}</span>:{' '}
                        {item.reason}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
          </div>
        )}
      </section>
    </div>
  );
}
