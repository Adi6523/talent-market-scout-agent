export type ResearchRunStatus =
  | 'awaiting_clarification'
  | 'awaiting_plan_approval'
  | 'completed'
  | 'rejected'
  | 'failed';

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  checkpointer_backend: string;
}

export interface StartResearchRequest {
  request: string;
}

export interface ClarifyResearchRequest {
  answers: Record<string, string>;
}

export type ApprovalAction = 'approve' | 'modify' | 'reject';

export interface ApprovalRequest {
  action: ApprovalAction;
  modifications?: Record<string, unknown>;
  feedback?: string;
}

export interface ClarificationInterruptPayload {
  type: 'clarification_request';
  questions?: string[];
  ambiguity_reasons?: string[];
  current_details?: {
    role?: string | null;
    location?: string | null;
    seniority?: string | null;
  };
}

export interface SearchPlanReview {
  target_role?: string;
  location?: string;
  country?: string | null;
  seniority?: string | null;
  work_mode?: string | null;
  currency?: string | null;
  search_keywords?: string[];
  title_variations?: string[];
  location_variations?: string[];
  selected_providers?: string[];
  search_filters?: {
    job_type?: string | null;
    date_range?: string | null;
    work_mode?: string | null;
  };
  maximum_results?: number;
  planned_expansion_strategy?: string;
}

export interface SearchPlanApprovalInterruptPayload {
  type: 'search_plan_approval';
  status?: string;
  approval_attempts?: number;
  validation_error?: string | null;
  search_plan_review?: SearchPlanReview;
  allowed_actions?: string[];
}

export type PendingInterruptPayload =
  | ClarificationInterruptPayload
  | SearchPlanApprovalInterruptPayload
  | { type?: string; [key: string]: unknown };

export interface ResearchProgress {
  role: string | null;
  location: string | null;
  seniority: string | null;
  work_mode: string | null;
  currency: string | null;
  is_clear: boolean | null;
  clarification_completed: boolean;
  clarification_attempts: number;
  search_plan_approval_status: string | null;
  approval_attempts: number;
  postings_retained: number;
  expansion_rounds_used: number;
  market_brief_generated: boolean;
}

export interface ResearchStatusResponse {
  research_id: string;
  thread_id: string;
  status: ResearchRunStatus;
  original_request: string;
  pending_interrupt: PendingInterruptPayload | null;
  progress: ResearchProgress;
  errors: string[];
}

export interface SearchPlanResponse {
  research_id: string;
  thread_id: string;
  status: ResearchRunStatus;
  search_plan_approval_status: string | null;
  approval_attempts: number;
  approval_feedback: string | null;
  search_plan_review: SearchPlanReview | null;
  search_plan: Record<string, unknown> | null;
}

export type ConfidenceLevel = 'High' | 'Medium' | 'Low';
export type HiringOutlook = 'Favourable' | 'Competitive' | 'Hard to fill';
export type OutlookBasis = 'sufficient_evidence' | 'insufficient_evidence';
export type MetricSource = 'demand' | 'compensation' | 'skills';

export interface KeyInsight {
  insight: string;
  confidence: ConfidenceLevel;
  supporting_posting_count: number;
  evidence: string;
  metric_source: MetricSource;
  metric_value: number | null;
}

export interface BriefRecommendations {
  suggested_job_title: string;
  salary_band: string | null;
  top_skills: string[];
}

export interface ProviderCoverageStats {
  raw_results?: number;
  relevant_results?: number;
  unique_results?: number;
  retained_results?: number;
  failures?: number;
  error?: string | null;
}

export interface RejectionReasonItem {
  provider: string;
  title: string;
  location: string;
  reason: string;
}

export interface RunNotes {
  original_hiring_request: string;
  clarification_questions_asked: string[];
  clarification_answers: Record<string, string>;
  postings_analysed: number;
  source_posting_counts: Record<string, number>;
  geographic_breakdown: Record<string, number>;
  location_distribution: Record<string, number>;
  provider_coverage: Record<string, ProviderCoverageStats>;
  providers_skipped?: Record<string, string>;
  providers_remote_fallback?: Record<string, string>;
  provider_execution_status?: Record<string, string>;
  rejection_reasons?: RejectionReasonItem[];
  search_outcome_breakdown?: Record<string, number>;
  assumptions: string[];
  relevant_limitations: string[];
}

export interface MarketBrief {
  executive_summary: string;
  key_insights: KeyInsight[];
  recommendations: BriefRecommendations;
  hiring_outlook: HiringOutlook;
  outlook_basis?: OutlookBasis;
  hiring_outlook_reason: string;
  run_notes: RunNotes;
}

export interface EmployerCount {
  employer: string;
  count: number;
}

export interface DateDistribution {
  date: string;
  count: number;
}

export interface DemandAnalysis {
  total_analyzed_postings: number;
  unique_postings: number;
  duplicate_excluded_count: number;
  missing_company_count: number;
  missing_date_count: number;
  most_recent_posting_date: string | null;
  oldest_posting_date: string | null;
  top_employers: EmployerCount[];
  employer_counts: Record<string, number>;
  posting_date_distribution: DateDistribution[];
  provider_counts: Record<string, number>;
  geographic_breakdown: Record<string, number>;
  country_distribution: Record<string, number>;
  location_distribution: Record<string, number>;
  supporting_evidence_counts: Record<string, number>;
}

export interface CompensationAnalysis {
  status: 'available' | 'unavailable';
  unavailable_reason: string | null;
  total_analyzed_postings: number;
  unique_postings: number;
  postings_with_salary: number;
  postings_without_salary: number;
  salary_disclosure_percentage: number;
  malformed_excluded_count: number;
  currency: string | null;
  salary_period: string | null;
  salary_segment: string | null;
  minimum_salary: number | null;
  maximum_salary: number | null;
  median_salary: number | null;
  percentile_25: number | null;
  percentile_75: number | null;
  middle_50_range: [number, number] | null;
  disclosed_count: number;
  predicted_count: number;
  predicted_currency: string | null;
  predicted_minimum_salary: number | null;
  predicted_maximum_salary: number | null;
  predicted_median_salary: number | null;
  mixed_currencies_detected: string[];
  mixed_periods_detected: string[];
  requested_currency?: string | null;
  currency_mismatch_note?: string | null;
  supporting_evidence_count: number;
}

export interface SkillCount {
  skill: string;
  count: number;
  percentage: number;
}

export interface SkillAnalysis {
  total_analyzed_postings: number;
  unique_postings: number;
  postings_with_skills: number;
  postings_without_skills: number;
  postings_with_description: number;
  missing_description_count: number;
  top_skills: SkillCount[];
  evidence_counts: Record<string, number>;
  skill_provenance: Record<string, number>;
}

export interface MarketAnalytics {
  total_analyzed_postings: number;
  unique_postings: number;
  batch_count: number;
  providers: string[];
  demand: DemandAnalysis;
  compensation: CompensationAnalysis;
  skills: SkillAnalysis;
}

export interface JobPostingItem {
  title: string;
  company: string;
  location: string;
  description?: string | null;
  skills: string[];
  salary_min?: number | null;
  salary_max?: number | null;
  currency?: string | null;
  experience?: string | null;
  posted_at?: string | null;
  work_mode?: string | null;
  url?: string | null;
  source: string;
  raw_metadata?: Record<string, unknown>;
}

export interface MarketBriefReportResponse {
  research_id: string;
  thread_id: string;
  report_status: 'generated' | 'not_generated' | 'rejected';
  generation_method: 'gemini' | 'deterministic_fallback' | null;
  market_brief: MarketBrief | null;
  market_analytics: MarketAnalytics | null;
  job_postings?: JobPostingItem[];
  limitations: string[];
  errors: string[];
}

export interface TrackedResearchRun {
  research_id: string;
  thread_id: string;
  original_request: string;
  role: string | null;
  location: string | null;
  status: ResearchRunStatus;
  market_brief_generated: boolean;
  backend_confirmed: boolean;
  last_synced_at: string | null;
  created_at: string;
  updated_at: string;
}
