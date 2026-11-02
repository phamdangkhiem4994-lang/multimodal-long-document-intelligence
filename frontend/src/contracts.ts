export interface BoundingBox { x0: number; y0: number; x1: number; y1: number }
export interface DocumentSummary { document_id: string; title: string; page_count: number; status: string }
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
