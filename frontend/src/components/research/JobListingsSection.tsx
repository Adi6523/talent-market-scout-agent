import {
  Briefcase,
  Building2,
  Calendar,
  DollarSign,
  ExternalLink,
  Filter,
  Globe2,
  Info,
  MapPin,
  Search,
  X,
} from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import type { JobPostingItem } from '../../types/api';

interface JobListingsSectionProps {
  postings: JobPostingItem[];
  totalRawCount: number;
  totalRelevantUniqueCount: number;
  selectedCompanyFilter: string;
  onCompanyFilterChange: (company: string) => void;
}

const PAGE_SIZE = 10;

function formatPostingSalary(posting: JobPostingItem): {
  label: string;
  isDisclosed: boolean;
} {
  const { salary_min, salary_max, currency, raw_metadata } = posting;
  const hasMin = salary_min !== null && salary_min !== undefined;
  const hasMax = salary_max !== null && salary_max !== undefined;
  if (!hasMin && !hasMax) {
    return { label: 'Salary not disclosed', isDisclosed: false };
  }
  const fmt = (val: number) =>
    new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 }).format(val);
  const currPrefix = currency ? `${currency} ` : '';
  let rangeText = '';
  if (hasMin && hasMax && salary_min !== salary_max) {
    rangeText = `${currPrefix}${fmt(salary_min!)} – ${fmt(salary_max!)}`;
  } else {
    const single = (hasMin ? salary_min : salary_max)!;
    rangeText = `${currPrefix}${fmt(single)}`;
  }
  const isPredicted = Boolean(raw_metadata && raw_metadata.salary_is_predicted);
  return {
    label: isPredicted ? `${rangeText} (Predicted)` : rangeText,
    isDisclosed: true,
  };
}

function isSafeHttpUrl(url: string | null | undefined): url is string {
  if (!url) return false;
  return url.startsWith('https://') || url.startsWith('http://');
}

export function JobListingsSection({
  postings,
  totalRawCount,
  totalRelevantUniqueCount,
  selectedCompanyFilter,
  onCompanyFilterChange,
}: JobListingsSectionProps) {
  const [titleQuery, setTitleQuery] = useState('');
  const [companyQuery, setCompanyQuery] = useState('');
  const [locationFilter, setLocationFilter] = useState('');
  const [workModeFilter, setWorkModeFilter] = useState('');
  const [providerFilter, setProviderFilter] = useState('');
  const [currentPage, setCurrentPage] = useState(1);

  const companies = useMemo(
    () =>
      Array.from(
        new Set(postings.map((p) => p.company?.trim()).filter(Boolean) as string[])
      ).sort((a, b) => a.localeCompare(b)),
    [postings]
  );

  const locations = useMemo(
    () =>
      Array.from(
        new Set(postings.map((p) => p.location?.trim()).filter(Boolean) as string[])
      ).sort((a, b) => a.localeCompare(b)),
    [postings]
  );

  const workModes = useMemo(
    () =>
      Array.from(
        new Set(
          postings
            .map((p) => (p.work_mode ? p.work_mode.trim() : ''))
            .filter(Boolean)
        )
      ).sort((a, b) => a.localeCompare(b)),
    [postings]
  );

  const providers = useMemo(
    () =>
      Array.from(
        new Set(postings.map((p) => p.source?.trim()).filter(Boolean) as string[])
      ).sort((a, b) => a.localeCompare(b)),
    [postings]
  );

  const filteredPostings = useMemo(() => {
    const tq = titleQuery.trim().toLowerCase();
    const cq = companyQuery.trim().toLowerCase();
    return postings.filter((p) => {
      if (tq && !(p.title ?? '').toLowerCase().includes(tq)) return false;
      if (cq && !(p.company ?? '').toLowerCase().includes(cq)) return false;
      if (
        selectedCompanyFilter &&
        (p.company ?? '').trim() !== selectedCompanyFilter
      ) {
        return false;
      }
      if (locationFilter && (p.location ?? '').trim() !== locationFilter) {
        return false;
      }
      if (workModeFilter && (p.work_mode ?? '').trim() !== workModeFilter) {
        return false;
      }
      if (providerFilter && (p.source ?? '').trim() !== providerFilter) {
        return false;
      }
      return true;
    });
  }, [
    postings,
    titleQuery,
    companyQuery,
    selectedCompanyFilter,
    locationFilter,
    workModeFilter,
    providerFilter,
  ]);

  useEffect(() => {
    setCurrentPage(1);
  }, [
    titleQuery,
    companyQuery,
    selectedCompanyFilter,
    locationFilter,
    workModeFilter,
    providerFilter,
    postings.length,
  ]);

  const totalPages = Math.max(1, Math.ceil(filteredPostings.length / PAGE_SIZE));
  const safePage = Math.min(currentPage, totalPages);
  const startIdx = (safePage - 1) * PAGE_SIZE;
  const pageItems = filteredPostings.slice(startIdx, startIdx + PAGE_SIZE);

  const hasActiveFilters = Boolean(
    titleQuery ||
      companyQuery ||
      selectedCompanyFilter ||
      locationFilter ||
      workModeFilter ||
      providerFilter
  );

  const clearFilters = () => {
    setTitleQuery('');
    setCompanyQuery('');
    onCompanyFilterChange('');
    setLocationFilter('');
    setWorkModeFilter('');
    setProviderFilter('');
  };

  const isTruncated =
    totalRelevantUniqueCount > postings.length || totalRawCount > postings.length;

  return (
    <section
      id="job-listings-section"
      className="rounded-xl border border-slate-200 bg-white p-6 shadow-2xs"
    >
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-200 pb-4">
        <div>
          <div className="flex items-center gap-2">
            <Briefcase className="h-4 w-4 text-indigo-600" />
            <h3 className="text-sm font-semibold text-slate-900">
              Job Listings — {postings.length} Relevant Opening
              {postings.length === 1 ? '' : 's'}
            </h3>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Individual normalized postings retained for this market brief. Every
            field below comes directly from the retrieved provider records.
          </p>
        </div>

        {hasActiveFilters && (
          <button
            type="button"
            onClick={clearFilters}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
          >
            <X className="h-3.5 w-3.5" />
            Clear filters
          </button>
        )}
      </div>

      {isTruncated && postings.length > 0 && (
        <div className="mt-4 flex items-start gap-2 rounded-lg border border-indigo-200 bg-indigo-50/70 px-3.5 py-2.5 text-xs text-indigo-900">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-indigo-600" />
          <span>
            Showing <strong>{postings.length}</strong> retained openings
            {totalRelevantUniqueCount > postings.length
              ? ` (capped from ${totalRelevantUniqueCount} unique relevant postings after deduplication`
              : ''}
            {totalRawCount > postings.length
              ? `${totalRelevantUniqueCount > postings.length ? ', and ' : ' (from '}${totalRawCount} raw postings fetched across providers before filtering and deduplication)`
              : totalRelevantUniqueCount > postings.length
                ? ')'
                : ''}
            .
          </span>
        </div>
      )}

      {postings.length === 0 ? (
        <div className="mt-4 rounded-lg border border-slate-200 bg-slate-50 p-6 text-center text-xs text-slate-600">
          Zero relevant job postings were retained for this search. No job
          listings are available to display.
        </div>
      ) : (
        <>
          {/* Filter controls */}
          <div className="mt-4 grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-6">
            <div className="relative">
              <Search className="pointer-events-none absolute top-2.5 left-2.5 h-3.5 w-3.5 text-slate-400" />
              <input
                type="text"
                value={titleQuery}
                onChange={(e) => setTitleQuery(e.target.value)}
                placeholder="Search title..."
                aria-label="Search job listings by title"
                className="w-full rounded-lg border border-slate-200 bg-white py-1.5 pr-2.5 pl-8 text-xs text-slate-800 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div className="relative">
              <Building2 className="pointer-events-none absolute top-2.5 left-2.5 h-3.5 w-3.5 text-slate-400" />
              <input
                type="text"
                value={companyQuery}
                onChange={(e) => setCompanyQuery(e.target.value)}
                placeholder="Search company..."
                aria-label="Search job listings by company"
                className="w-full rounded-lg border border-slate-200 bg-white py-1.5 pr-2.5 pl-8 text-xs text-slate-800 placeholder:text-slate-400 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <select
              value={selectedCompanyFilter}
              onChange={(e) => onCompanyFilterChange(e.target.value)}
              aria-label="Filter by company"
              className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 focus:border-indigo-500 focus:outline-none"
            >
              <option value="">All Companies ({companies.length})</option>
              {companies.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>

            <select
              value={locationFilter}
              onChange={(e) => setLocationFilter(e.target.value)}
              aria-label="Filter by location"
              className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 focus:border-indigo-500 focus:outline-none"
            >
              <option value="">All Locations ({locations.length})</option>
              {locations.map((loc) => (
                <option key={loc} value={loc}>
                  {loc}
                </option>
              ))}
            </select>

            <select
              value={workModeFilter}
              onChange={(e) => setWorkModeFilter(e.target.value)}
              aria-label="Filter by work mode"
              className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 focus:border-indigo-500 focus:outline-none"
            >
              <option value="">All Work Modes</option>
              {workModes.map((wm) => (
                <option key={wm} value={wm}>
                  {wm}
                </option>
              ))}
            </select>

            <select
              value={providerFilter}
              onChange={(e) => setProviderFilter(e.target.value)}
              aria-label="Filter by provider"
              className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 focus:border-indigo-500 focus:outline-none"
            >
              <option value="">All Providers ({providers.length})</option>
              {providers.map((prov) => (
                <option key={prov} value={prov}>
                  {prov}
                </option>
              ))}
            </select>
          </div>

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
            <span className="inline-flex items-center gap-1.5">
              <Filter className="h-3.5 w-3.5" />
              Showing{' '}
              <strong>
                {filteredPostings.length === 0 ? 0 : startIdx + 1}–
                {Math.min(startIdx + PAGE_SIZE, filteredPostings.length)}
              </strong>{' '}
              of <strong>{filteredPostings.length}</strong> matching posting
              {filteredPostings.length === 1 ? '' : 's'}
            </span>
            {selectedCompanyFilter && (
              <span className="rounded-full border border-indigo-200 bg-indigo-50 px-2.5 py-0.5 text-[11px] font-medium text-indigo-700">
                Employer filter: {selectedCompanyFilter}
              </span>
            )}
          </div>

          {pageItems.length === 0 ? (
            <div className="mt-4 rounded-lg border border-slate-200 bg-slate-50 p-6 text-center text-xs text-slate-600">
              No postings match the current filters.
            </div>
          ) : (
            <div className="mt-4 space-y-3">
              {pageItems.map((posting, idx) => {
                const salary = formatPostingSalary(posting);
                const visibleSkills = (posting.skills ?? []).slice(0, 8);
                const extraSkillsCount = Math.max(
                  0,
                  (posting.skills?.length ?? 0) - visibleSkills.length
                );

                return (
                  <article
                    key={`${posting.source}-${posting.url ?? posting.title}-${startIdx + idx}`}
                    className="rounded-xl border border-slate-200 bg-slate-50/40 p-4 transition-colors hover:border-slate-300 hover:bg-white"
                  >
                    <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-start">
                      <div className="space-y-1.5">
                        <div className="flex flex-wrap items-center gap-2">
                          <h4 className="text-sm font-semibold text-slate-900">
                            {posting.title}
                          </h4>
                          <span className="rounded-full border border-slate-200 bg-white px-2 py-0.5 font-mono text-[10px] font-medium text-slate-600">
                            {posting.source}
                          </span>
                          {posting.work_mode && (
                            <span className="rounded-full border border-indigo-200 bg-indigo-50 px-2 py-0.5 text-[10px] font-medium capitalize text-indigo-700">
                              {posting.work_mode}
                            </span>
                          )}
                        </div>

                        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-600">
                          <span className="inline-flex items-center gap-1 font-medium text-slate-800">
                            <Building2 className="h-3.5 w-3.5 text-slate-400" />
                            {posting.company || 'Company undisclosed'}
                          </span>
                          <span className="inline-flex items-center gap-1">
                            <MapPin className="h-3.5 w-3.5 text-slate-400" />
                            {posting.location || 'Location unavailable'}
                          </span>
                          <span className="inline-flex items-center gap-1">
                            <DollarSign className="h-3.5 w-3.5 text-slate-400" />
                            <span
                              className={
                                salary.isDisclosed
                                  ? 'font-medium text-slate-800'
                                  : 'text-slate-500'
                              }
                            >
                              {salary.label}
                            </span>
                          </span>
                          {posting.experience && (
                            <span className="inline-flex items-center gap-1">
                              <Globe2 className="h-3.5 w-3.5 text-slate-400" />
                              {posting.experience}
                            </span>
                          )}
                          <span className="inline-flex items-center gap-1 text-slate-500">
                            <Calendar className="h-3.5 w-3.5 text-slate-400" />
                            {posting.posted_at || 'Date not disclosed'}
                          </span>
                        </div>
                      </div>

                      <div className="shrink-0">
                        {isSafeHttpUrl(posting.url) ? (
                          <a
                            href={posting.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-medium text-indigo-700 hover:bg-indigo-100"
                          >
                            <span>View Job</span>
                            <ExternalLink className="h-3.5 w-3.5" />
                          </a>
                        ) : (
                          <span className="inline-block rounded-lg border border-slate-200 bg-slate-100 px-2.5 py-1 text-[11px] text-slate-500">
                            No URL provided
                          </span>
                        )}
                      </div>
                    </div>

                    {visibleSkills.length > 0 && (
                      <div className="mt-2.5 flex flex-wrap gap-1.5">
                        {visibleSkills.map((skill) => (
                          <span
                            key={skill}
                            className="rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[11px] text-slate-700"
                          >
                            {skill}
                          </span>
                        ))}
                        {extraSkillsCount > 0 && (
                          <span className="px-1.5 py-0.5 text-[11px] text-slate-500">
                            +{extraSkillsCount} more
                          </span>
                        )}
                      </div>
                    )}
                  </article>
                );
              })}
            </div>
          )}

          {/* Pagination */}
          {totalPages > 1 && (
            <div className="mt-4 flex items-center justify-between border-t border-slate-200 pt-4 text-xs">
              <span className="text-slate-500">
                Page {safePage} of {totalPages}
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={safePage <= 1}
                  onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
                  className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 font-medium text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  Previous
                </button>
                <button
                  type="button"
                  disabled={safePage >= totalPages}
                  onClick={() =>
                    setCurrentPage((p) => Math.min(totalPages, p + 1))
                  }
                  className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 font-medium text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  Next
                </button>
              </div>
            </div>
          )}
        </>
      )}
    </section>
  );
}
