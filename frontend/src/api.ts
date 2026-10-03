import type { Answer, DocumentSummary, Page, UploadResult, HistoryItem, UploadJob, ModelRuntime, ModelJob, ModelActivation } from './contracts';

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({detail: 'Backend không phản hồi'}));
    throw new Error(typeof body.detail === 'string' ? body.detail : `Yêu cầu không hợp lệ (${response.status})`);
  }
  return response.json();
}
export const api = {
  documents: (archived = false) => request<DocumentSummary[]>(`/documents?archived=${archived}`),
  history: (id: string) => request<HistoryItem[]>(`/documents/${id}/history`),
  archive: (id: string) => request(`/documents/${id}/archive`, {method: 'POST'}),
  restore: (id: string) => request(`/documents/${id}/restore`, {method: 'POST'}),
  submit: (file: File) => { const form = new FormData(); form.append('file', file); return request<UploadJob>('/document-jobs', {method: 'POST', body: form}); },
  job: (id: string) => request<UploadJob>(`/document-jobs/${id}`),
  page: (id: string, number: number) => request<Page>(`/documents/${id}/pages/${number}`),
  image: (id: string, number: number) => `/api/documents/${id}/pages/${number}/image`,
  evidenceImage: (id: string, evidenceId: string) => `/api/documents/${encodeURIComponent(id)}/evidence/${encodeURIComponent(evidenceId)}/image`,
  pdf: (id: string) => `/api/documents/${id}/file`,
  pdfData: (id: string) => `/api/documents/${id}/pdf-data`,
  upload: (file: File) => { const form = new FormData(); form.append('file', file); return request<UploadResult>('/documents', {method: 'POST', body: form}); },
  query: (question: string, document_id: string) => request<Answer>('/query', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question, document_id, top_k: 5})
  }),
  modelRuntime: () => request<ModelRuntime>('/model-runtime'),
  downloadModelProfile: (profileId: string) => request<ModelJob>(`/model-profiles/${profileId}/download`, {method: 'POST'}),
  modelJob: (jobId: string) => request<ModelJob>(`/model-jobs/${jobId}`),
  activateModelProfile: (profileId: string) => request<ModelActivation>(`/model-profiles/${profileId}/activate`, {method: 'POST'})
};
