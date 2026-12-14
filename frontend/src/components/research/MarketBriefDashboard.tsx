import {
  AlertCircle,
  AlertTriangle,
  Award,
  Briefcase,
  Building2,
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
import { useMemo, useState } from 'react';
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
import { JobListingsSection } from './JobListingsSection';

interface MarketBriefDashboardProps {
  researchId: string;
  role: string | null;
  location: string | null;
  report: MarketBriefReportResponse;
}

const GEO_LABELS: Record<string, string> = {
  local_city: 'Local City',
  other_same_country: 'Other City in Same Country',
  other_country: 'Other Country',
  country_remote: 'Country-Eligible Remote',
  worldwide_remote: 'Worldwide Remote',
  unknown: 'Unknown Location',
};

const GEO_COLORS = ['#4f46e5', '#8b5cf6', '#0ea5e9', '#10b981', '#f59e0b', '#94a3b8'];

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

const STATUS_BADGE_STYLES: Record<string, string> = {
  executed: 'border-emerald-200 bg-emerald-50 text-emerald-700',
  remote_fallback_only: 'border-indigo-200 bg-indigo-50 text-indigo-700',
  skipped: 'border-slate-200 bg-slate-100 text-slate-600',
  failed: 'border-rose-200 bg-rose-50 text-rose-700',
};

const STATUS_LABELS: Record<string, string> = {
  executed: 'Executed',
  remote_fallback_only: 'Remote Fallback Only',
  skipped: 'Skipped',
  failed: 'Failed',
};

const REGISTERED_PROVIDERS = [
  'youth4work',
  'arbeitnow',
  'jobicy',
  'yubhub',
  'himalayas',
  'remotive',
  'greenhouse',
  'lever',
  'ashby',
  'adzuna',
  'jooble',
  'usajobs',
];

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
  const [selectedCompanyFilter, setSelectedCompanyFilter] = useState('');

  const jobPostings = report.job_postings ?? [];

  // Derive employer breakdown (count, share %, locations, job titles) from retained postings
  const employerDetails = useMemo(() => {
    const map = new Map<
      string,
      { count: number; locations: Set<string>; titles: Set<string> }
    >();
    for (const p of jobPostings) {
      const company = (p.company ?? '').trim() || 'Company undisclosed';
      let entry = map.get(company);
      if (!entry) {
        entry = { count: 0, locations: new Set(), titles: new Set() };
        map.set(company, entry);
      }
      entry.count += 1;
      if (p.location?.trim()) entry.locations.add(p.location.trim());
      if (p.title?.trim()) entry.titles.add(p.title.trim());
    }
    return map;
  }, [jobPostings]);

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
  const providerCoverage = runNotes.provider_coverage ?? {};
  const providerStatuses = runNotes.provider_execution_status ?? {};
  const providersSkipped = runNotes.providers_skipped ?? {};
  const providersRemoteFallback = runNotes.providers_remote_fallback ?? {};
  const sourceCountsEntries = Object.entries(
    runNotes.source_posting_counts ?? {}
  );

  // Build unified provider rows across coverage, skipped, and remote fallback records
  const allProviderNames = Array.from(
    new Set([
      ...Object.keys(providerCoverage),
      ...Object.keys(providerStatuses),
      ...Object.keys(providersSkipped),
      ...Object.keys(providersRemoteFallback),
    ])
  ).sort((a, b) => a.localeCompare(b));

  const providerRows = allProviderNames.map((prov) => {
    const stats = providerCoverage[prov];
    const explicitStatus = providerStatuses[prov];
    let status = explicitStatus;
    if (!status) {
      if (stats?.error) {
        status = 'failed';
      } else if (providersRemoteFallback[prov]) {
        status = 'remote_fallback_only';
      } else if (providersSkipped[prov]) {
        status = 'skipped';
      } else {
        status = 'executed';
      }
    }
    const rawCount = stats?.raw_results ?? 0;
    const relevantCount = stats?.relevant_results ?? 0;
    const uniqueCount = stats?.unique_results ?? 0;
    const retainedCount = stats?.retained_results ?? 0;
    const duplicatesRemoved = Math.max(0, relevantCount - uniqueCount);
    const note =
      stats?.error ??
      providersRemoteFallback[prov] ??
      providersSkipped[prov] ??
      null;

    return {
      provider: prov,
      status,
      rawCount,
      relevantCount,
      uniqueCount,
      retainedCount,
      duplicatesRemoved,
      note,
    };
  });

  const totalRawCount = providerRows.reduce((acc, r) => acc + r.rawCount, 0);
  const totalRelevantCount = providerRows.reduce(
    (acc, r) => acc + r.relevantCount,
    0
  );
  const totalUniqueFromProviders = providerRows.reduce(
    (acc, r) => acc + r.uniqueCount,
    0
  );
  const totalUniqueCount =
    providerRows.length > 0
      ? totalUniqueFromProviders
      : (demand?.unique_postings ??
          runNotes.postings_analysed ??
          jobPostings.length);
  const totalDuplicatesRemoved =
    providerRows.length > 0
      ? Math.max(0, totalRelevantCount - totalUniqueFromProviders)
      : (demand?.duplicate_excluded_count ?? 0);
  const retainedTotal = jobPostings.length || runNotes.postings_analysed;
  const providersCalledCount = providerRows.filter(
    (r) => r.status === 'executed' || r.status === 'remote_fallback_only'
  ).length;

  const employerRows =
    topEmployers.length > 0
      ? topEmployers.slice(0, 12).map((emp) => {
          const detail = employerDetails.get(emp.employer);
          const denom = retainedTotal > 0 ? retainedTotal : totalUniqueCount;
          const sharePct =
            denom > 0 ? Math.round((emp.count / denom) * 1000) / 10 : 0;
          return {
            employer: emp.employer,
            count: emp.count,
            sharePct,
            locations: detail ? Array.from(detail.locations) : [],
            titles: detail ? Array.from(detail.titles) : [],
          };
        })
      : Array.from(employerDetails.entries())
          .sort((a, b) => b[1].count - a[1].count)
          .slice(0, 12)
          .map(([employer, detail]) => ({
            employer,
            count: detail.count,
            sharePct:
              retainedTotal > 0
                ? Math.round((detail.count / retainedTotal) * 1000) / 10
                : 0,
            locations: Array.from(detail.locations),
            titles: Array.from(detail.titles),
          }));

  const handleSelectEmployer = (employer: string) => {
    const next = selectedCompanyFilter === employer ? '' : employer;
    setSelectedCompanyFilter(next);
    if (next) {
      document
        .getElementById('job-listings-section')
        ?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  };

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
              drawn from this search. Review the Search Sources and Execution
              Details section below for excluded postings and skipped providers.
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

      {/* 1. Market Overview */}
      <section className="space-y-4">
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-2xs">
          <div className="flex flex-col justify-between gap-4 border-b border-slate-200 pb-5 lg:flex-row lg:items-start">
            <div className="space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="rounded-full border border-indigo-200 bg-indigo-50 px-2.5 py-0.5 text-[11px] font-semibold text-indigo-700">
                  1. Market Overview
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
        </div>

        {/* Demand KPIs */}
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
            <p className="text-xs font-medium text-slate-500">
              Retained Postings (Analysed)
            </p>
            <p className="mt-2 text-2xl font-semibold text-slate-900">
              {runNotes.postings_analysed}
            </p>
            <p className="mt-1 text-[11px] text-slate-500">
              {totalUniqueCount > runNotes.postings_analysed
                ? `Capped from ${totalUniqueCount} unique relevant`
                : 'Sample retrieved (not total market demand)'}
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
            <p className="text-xs font-medium text-slate-500">
              Unique Relevant (Post-Dedup)
            </p>
            <p className="mt-2 text-2xl font-semibold text-slate-900">
              {totalUniqueCount}
            </p>
            <p className="mt-1 text-[11px] text-slate-500">
              {providerRows.length > 0
                ? `${totalRawCount} raw · ${totalRelevantCount} relevant · ${totalDuplicatesRemoved} deduped`
                : `Duplicates excluded: ${totalDuplicatesRemoved}`}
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

        {/* Geographic Distribution */}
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
            <p className="py-8 text-center text-xs text-slate-500">
              No geographic breakdown recorded.
            </p>
          ) : (
            <div className="mt-4 grid grid-cols-1 items-center gap-6 lg:grid-cols-2">
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={geoEntries}
                      dataKey="value"
                      nameKey="name"
                      cx="50%"
                      cy="48%"
                      innerRadius={45}
                      outerRadius={76}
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
              <div className="space-y-2 text-xs">
                {geoEntries.map((entry) => (
                  <div
                    key={entry.key}
                    className="flex items-center justify-between rounded-md bg-slate-50 px-3 py-2"
                  >
                    <span className="text-slate-600">{entry.name}</span>
                    <span className="font-semibold text-slate-900">
                      {entry.value}
                    </span>
                  </div>
                ))}
                {(demand?.geographic_breakdown?.local_city ?? 0) === 0 &&
                  ((demand?.geographic_breakdown?.worldwide_remote ?? 0) > 0 ||
                    (demand?.geographic_breakdown?.country_remote ?? 0) > 0) && (
                    <p className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-[11px] text-slate-600">
                      No locally based postings were found for the target city;
                      retained postings are remote/non-local opportunities.
                    </p>
                  )}
              </div>
            </div>
          )}
        </div>
      </section>

      {/* 2. Job Listings */}
      <JobListingsSection
        postings={jobPostings}
        totalRawCount={totalRawCount}
        totalRelevantUniqueCount={totalUniqueCount}
        selectedCompanyFilter={selectedCompanyFilter}
        onCompanyFilterChange={setSelectedCompanyFilter}
      />

      {/* 3. Hiring Employers */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-2xs">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
          <div className="flex items-center gap-2">
            <Building2 className="h-4 w-4 text-indigo-600" />
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Hiring Employers
              </h3>
              <p className="text-[11px] text-slate-500">
                Click an employer row to filter the Job Listings section above
                to its postings.
              </p>
            </div>
          </div>
          {selectedCompanyFilter && (
            <button
              type="button"
              onClick={() => setSelectedCompanyFilter('')}
              className="rounded-lg border border-indigo-200 bg-indigo-50 px-2.5 py-1 text-xs font-medium text-indigo-700 hover:bg-indigo-100"
            >
              Showing: {selectedCompanyFilter} (Reset)
            </button>
          )}
        </div>

        {employerRows.length === 0 ? (
          <p className="py-6 text-center text-xs text-slate-500">
            No hiring employers recorded for this search.
          </p>
        ) : (
          <div className="mt-4 overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 text-slate-500">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Employer</th>
                  <th className="px-4 py-2.5 text-right font-medium">
                    Postings
                  </th>
                  <th className="px-4 py-2.5 text-right font-medium">Share</th>
                  <th className="px-4 py-2.5 font-medium">Locations</th>
                  <th className="px-4 py-2.5 font-medium">Job Titles</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {employerRows.map((emp) => {
                  const isSelected = selectedCompanyFilter === emp.employer;
                  return (
                    <tr
                      key={emp.employer}
                      onClick={() => handleSelectEmployer(emp.employer)}
                      className={`cursor-pointer transition-colors ${
                        isSelected
                          ? 'bg-indigo-50/70'
                          : 'hover:bg-slate-50'
                      }`}
                    >
                      <td className="px-4 py-2.5 font-medium text-indigo-700">
                        <span className="underline-offset-2 hover:underline">
                          {emp.employer}
                        </span>
                      </td>
                      <td className="px-4 py-2.5 text-right font-semibold text-slate-800">
                        {emp.count}
                      </td>
                      <td className="px-4 py-2.5 text-right text-slate-600">
                        {emp.sharePct}%
                      </td>
                      <td className="px-4 py-2.5 text-slate-600">
                        {emp.locations.length > 0
                          ? emp.locations.slice(0, 3).join(', ') +
                            (emp.locations.length > 3
                              ? ` (+${emp.locations.length - 3})`
                              : '')
                          : '—'}
                      </td>
                      <td className="px-4 py-2.5 text-slate-600">
                        {emp.titles.length > 0
                          ? emp.titles.slice(0, 2).join(', ') +
                            (emp.titles.length > 2
                              ? ` (+${emp.titles.length - 2})`
                              : '')
                          : '—'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* 4. Skills Analysis */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-2xs">
        <div className="flex items-center justify-between border-b border-slate-200 pb-3">
          <div className="flex items-center gap-2">
            <Award className="h-4 w-4 text-indigo-600" />
            <h3 className="text-sm font-semibold text-slate-900">
              Skills Analysis — Top Requested Skills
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
          <p className="py-10 text-center text-xs text-slate-500">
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
                <XAxis
                  type="number"
                  allowDecimals={false}
                  tick={{ fontSize: 11 }}
                />
                <YAxis
                  type="category"
                  dataKey="skill"
                  width={120}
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
      </section>

      {/* 5. Compensation Analysis */}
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

        {comp?.currency_mismatch_note && (
          <div
            role="status"
            className="mt-4 flex items-start gap-2.5 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-900"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
            <span>{comp.currency_mismatch_note}</span>
          </div>
        )}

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

      {/* 6. Market Insights and Recommendations */}
      <section className="space-y-6">
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-2xs">
          <div className="flex items-center gap-2 border-b border-slate-200 pb-3">
            <Lightbulb className="h-4 w-4 text-indigo-600" />
            <h3 className="text-sm font-semibold text-slate-900">
              Market Insights and Recommendations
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

          <div className="mt-6 border-t border-slate-200 pt-5">
            <h4 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
              <Briefcase className="h-3.5 w-3.5 text-indigo-600" />
              <span>Recruitment Recommendations</span>
            </h4>
            <div className="mt-3 grid grid-cols-1 gap-4 md:grid-cols-3">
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
                    <span className="text-xs text-slate-500">
                      None identified
                    </span>
                  )}
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Methodology & Limitations (accessible) + Collapsible Advanced Details */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-2xs">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-indigo-600" />
            <h3 className="text-sm font-semibold text-slate-900">
              Methodology, Limitations & Advanced Details
            </h3>
          </div>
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

        <details className="mt-5 rounded-lg border border-slate-200 bg-slate-50/60 p-4">
          <summary className="cursor-pointer select-none text-xs font-semibold text-slate-800 hover:text-indigo-700">
            Advanced Details — Search Sources, Provider Diagnostics & Excluded Postings (
            {providersCalledCount} active of {REGISTERED_PROVIDERS.length} registered
            {runNotes.rejection_reasons?.length
              ? ` · ${runNotes.rejection_reasons.length} excluded`
              : ''}
            )
          </summary>

          <div className="mt-4 space-y-5">
            <p className="rounded-lg border border-slate-200 bg-white px-3.5 py-2.5 text-xs text-slate-600">
              The registry supports <strong>{REGISTERED_PROVIDERS.length}</strong>{' '}
              providers ({REGISTERED_PROVIDERS.join(', ')}). Not all providers run
              for every search — selection depends on target geography, remote vs.
              local intent, configured ATS board slugs, and available API
              credentials.
            </p>

            {providerRows.length > 0 && (
              <div className="overflow-x-auto rounded-lg border border-slate-200 bg-white">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-slate-500">
                    <tr>
                      <th className="px-4 py-2.5 font-medium">Provider</th>
                      <th className="px-4 py-2.5 font-medium">Status</th>
                      <th className="px-4 py-2.5 text-right font-medium">Raw</th>
                      <th className="px-4 py-2.5 text-right font-medium">
                        Relevant
                      </th>
                      <th className="px-4 py-2.5 text-right font-medium">Unique</th>
                      <th className="px-4 py-2.5 text-right font-medium">
                        Retained
                      </th>
                      <th className="px-4 py-2.5 text-right font-medium">
                        Duplicates Removed
                      </th>
                      <th className="px-4 py-2.5 font-medium">Notes / Reason</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {providerRows.map((row) => (
                      <tr key={row.provider}>
                        <td className="px-4 py-2.5 font-mono font-medium text-slate-800">
                          {row.provider}
                          {row.provider === 'yubhub' && (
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
                        <td className="px-4 py-2.5">
                          <span
                            className={`inline-block rounded-full border px-2 py-0.5 text-[10px] font-medium ${
                              STATUS_BADGE_STYLES[row.status] ??
                              'border-slate-200 bg-slate-50 text-slate-700'
                            }`}
                          >
                            {STATUS_LABELS[row.status] ?? row.status}
                          </span>
                        </td>
                        <td className="px-4 py-2.5 text-right text-slate-600">
                          {row.rawCount}
                        </td>
                        <td className="px-4 py-2.5 text-right text-slate-600">
                          {row.relevantCount}
                        </td>
                        <td className="px-4 py-2.5 text-right text-slate-600">
                          {row.uniqueCount}
                        </td>
                        <td className="px-4 py-2.5 text-right font-semibold text-slate-900">
                          {row.retainedCount}
                        </td>
                        <td className="px-4 py-2.5 text-right text-slate-600">
                          {row.duplicatesRemoved}
                        </td>
                        <td className="px-4 py-2.5 text-slate-600">
                          {row.note ?? '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {runNotes.rejection_reasons &&
              runNotes.rejection_reasons.length > 0 && (
                <div className="border-t border-slate-200 pt-4">
                  <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Excluded Postings Sample ({runNotes.rejection_reasons.length})
                  </h4>
                  <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-slate-700">
                    {runNotes.rejection_reasons.slice(0, 8).map((item, idx) => (
                      <li key={`${idx}-${item.title}`}>
                        <span className="font-medium">
                          [{item.provider}] {item.title}
                        </span>
                        : {item.reason}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
          </div>
        </details>
      </section>
    </div>
  );
}
