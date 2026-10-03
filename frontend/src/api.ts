import type { Answer, DocumentSummary, Page, UploadResult } from './contracts';

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({detail: 'Backend không phản hồi'}));
    throw new Error(typeof body.detail === 'string' ? body.detail : `Yêu cầu không hợp lệ (${response.status})`);
  }
  return response.json();
}
export const api = {
  documents: () => request<DocumentSummary[]>('/documents'),
  page: (id: string, number: number) => request<Page>(`/documents/${id}/pages/${number}`),
  image: (id: string, number: number) => `/api/documents/${id}/pages/${number}/image`,
  pdf: (id: string) => `/api/documents/${id}/file`,
  upload: (file: File) => { const form = new FormData(); form.append('file', file); return request<UploadResult>('/documents', {method: 'POST', body: form}); },
  query: (question: string, document_id: string) => request<Answer>('/query', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question, document_id, top_k: 5})
  })
};
