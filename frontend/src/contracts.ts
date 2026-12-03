export interface BoundingBox { x0: number; y0: number; x1: number; y1: number }
export interface DocumentSummary { document_id: string; title: string; page_count: number; status: string; needs_reindex?: boolean }
export interface OutlineEntry { title: string; page: number; level: number }
export interface DocumentOutline { source: 'bookmarks' | 'printed' | null; entries: OutlineEntry[] }
export interface Evidence {
  evidence_id: string; document_id: string; page: number; bbox?: BoundingBox | null;
  type: string; content: string; section_id?: string | null; caption?: string;
  provenance: string[]; score?: number;
}
export interface SourceRef {
  evidence_id: string;
  document_id?: string | null;
  page?: number | null;
  bbox?: BoundingBox | null;
  row_index?: number | null;
  column_index?: number | null;
  header?: string | null;
  label?: string | null;
  raw_value?: string | null;
}
export interface SynthesisRequirement {
  requirement_id: string;
  question_text: string;
  kind: string;
  requested_years?: string[];
  requested_unit?: unknown;
  document_scope?: string | null;
  status: string;
}
export interface SynthesisFact {
  fact_id: string;
  metric: string;
  entity?: string | null;
  period?: string | null;
  value: string;
  raw_value?: string | null;
  unit?: string | null;
  source_refs: SourceRef[];
}
export interface SynthesisCalculation {
  calculation_id: string;
  operation: string;
  operand_fact_ids: string[];
  result: string;
  unit?: string | null;
  validation_status: string;
}
export interface SynthesisClaim {
  claim_id: string;
  requirement_id: string;
  text: string;
  status: string;
  evidence_ids: string[];
  source_refs: SourceRef[];
  calculation_ids: string[];
  reason?: string | null;
}
export interface SynthesisMetadata {
  version: number;
  status: string;
  requirements: SynthesisRequirement[];
  claims: SynthesisClaim[];
  facts: SynthesisFact[];
  calculations: SynthesisCalculation[];
}
export interface AnswerMetadata {
  synthesis?: SynthesisMetadata;
  [key: string]: unknown;
}
export interface Answer {
  answer: string; grounding_status: string; pages: number[]; evidence: Evidence[];
  query_id?: string | null; metadata?: AnswerMetadata;
}
export interface WorkspaceSource { document_id: string; evidence: Evidence[] }
export interface WorkspaceSynthesis {
  supported_document_ids: string[]; missing_document_ids: string[];
  common_statements: {text: string; sources: WorkspaceSource[]}[];
  related_statements?: {passages: (WorkspaceSource & {text: string})[]}[];
  comparisons: {metric: string; period: string; unit: string; same_value: boolean; numeric_summary?: {minimum: string; maximum: string; difference: string; minimum_document_ids: string[]; maximum_document_ids: string[]} | null; values: (WorkspaceSource & {value: string; source_refs: SourceRef[]; original_value?: string; original_unit?: string})[]}[];
}
export interface WorkspaceQueryResponse {
  results: {document_id: string; answer?: Answer; error?: string}[];
  synthesis: WorkspaceSynthesis;
  resolved_question?: string;
}
export interface WorkspaceQueryRound {
  round_id: string;
  question: string;
  resolved_question?: string | null;
  created_at: string;
  status: 'running' | 'complete' | 'failed' | 'cancelled' | 'interrupted';
  results: (WorkspaceQueryResponse['results'][number] & {document_title: string})[];
  synthesis: WorkspaceSynthesis | null;
  error: string | null;
}
export type WorkspaceQueryEvent =
  | {type: 'context'; resolved_question: string}
  | {type: 'progress'; stage: 'querying' | 'synthesizing'; document_id?: string; completed: number; total: number}
  | {type: 'result'; result: WorkspaceQueryResponse['results'][number]}
  | {type: 'complete'; synthesis: WorkspaceSynthesis}
  | {type: 'error'; error: string};
export interface Page { number: number; width: number; height: number }
export interface UploadResult extends DocumentSummary { warnings: {page: number; metadata: Record<string, unknown>}[] }
export interface HistoryItem { query_id: string; question: string; answer: Answer; created_at: string }
export interface UploadJob {
  job_id: string; filename: string; stage: string; result?: UploadResult; error?: string;
  phase?: 'pages' | 'text' | 'visual'; completed?: number; total?: number; elapsed_seconds?: number;
}
export interface ModelProfile {
  id: string; label: string; description: string; installed: boolean;
  missing_model_ids: string[]; download_size_mb: number;
}
export interface ModelRuntime {
  can_manage_profiles?: boolean;
  hardware: {ram_gb: number; cpu_threads: number; gpu_name?: string | null; vram_gb?: number | null};
  recommended_profile: string; active_profile?: string | null; profiles: ModelProfile[];
  embedding_provider: string; reranker_provider: string; visual_embedding_provider: string;
  vlm_provider: string; vlm_model?: string | null;
}
export interface ModelJob { job_id: string; profile_id: string; stage: string; error?: string }
export interface ModelActivation {
  active_profile: string; embedding_provider: string; reranker_provider: string;
  visual_embedding_provider: string; vlm_provider: string; reindexed_documents: number;
}
export interface UserProfile { user_id: string; email: string; display_name: string; created_at: string; bio: string; avatar: string; is_guest?: boolean }
export interface AuthStatus { has_account: boolean; authenticated: boolean; user: UserProfile | null }
export interface AuthSession { token: string; user: UserProfile }
export interface WorkspaceSummary {
  workspace_id: string; name: string; description: string; created_at: string;
  updated_at: string; document_count: number;
}
export interface WorkspaceDetail extends Omit<WorkspaceSummary, 'document_count'> {
  document_ids: string[]; documents?: {document_id: string; title: string}[];
}
export interface KnowledgeEntry {
  entry_id: string; title: string; content: string; document_id?: string | null;
  source_query_id?: string | null; created_at: string; updated_at: string;
}
export interface AppSettings {
  language: 'vi' | 'en'; theme: 'light' | 'dark' | 'system'; default_top_k: number; auto_save_notes: boolean;
  reader_zoom: number; restore_reading_page: boolean; note_sort: 'recent' | 'oldest' | 'title';
}
export interface DashboardData {
  metrics: {documents: number; archived_documents: number; query_count: number; workspace_count: number; knowledge_count: number};
  recent_documents: DocumentSummary[];
  recent_workspaces: WorkspaceSummary[];
  recent_knowledge: KnowledgeEntry[];
  recent_history: GlobalHistoryItem[];
}
export interface GlobalHistoryItem extends HistoryItem { document_id: string; document_title: string; focus_evidence?: Evidence }
