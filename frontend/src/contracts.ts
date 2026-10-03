export interface BoundingBox { x0: number; y0: number; x1: number; y1: number }
export interface DocumentSummary { document_id: string; title: string; page_count: number; status: string }
export interface Evidence {
  evidence_id: string; document_id: string; page: number; bbox?: BoundingBox | null;
  type: string; content: string; section_id?: string | null; caption?: string;
  provenance: string[]; score?: number;
}
export interface Answer { answer: string; grounding_status: string; pages: number[]; evidence: Evidence[]; query_id?: string | null }
export interface Page { number: number; width: number; height: number }
export interface UploadResult extends DocumentSummary { warnings: {page: number; metadata: Record<string, unknown>}[] }
export interface HistoryItem { query_id: string; question: string; answer: Answer; created_at: string }
export interface UploadJob { job_id: string; filename: string; stage: string; result?: UploadResult; error?: string }
