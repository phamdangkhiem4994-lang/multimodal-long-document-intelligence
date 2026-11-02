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
  submit: (file: File, onProgress?: (percent: number) => void): Promise<UploadJob> => new Promise((resolve, reject) => {
    const form = new FormData();
    form.append('file', file);
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/document-jobs');
    xhr.upload.onprogress = event => {
      if (event.lengthComputable && event.total > 0) {
        onProgress?.(Math.min(100, Math.round(event.loaded * 100 / event.total)));
      }
    };
    xhr.onload = () => {
      let body: unknown;
      try { body = JSON.parse(xhr.responseText); }
      catch { reject(new Error('Backend trả về phản hồi không hợp lệ.')); return; }
      if (xhr.status < 200 || xhr.status >= 300) {
        const detail = (body && typeof body === 'object' && 'detail' in body) ? body.detail : null;
        reject(new Error(typeof detail === 'string' ? detail : `Yêu cầu không hợp lệ (${xhr.status})`));
        return;
      }
      resolve(body as UploadJob);
    };
    xhr.onerror = () => reject(new Error('Không kết nối được backend khi tải PDF lên.'));
    xhr.onabort = () => reject(new Error('Đã hủy tải PDF lên.'));
    xhr.ontimeout = () => reject(new Error('Tải PDF lên quá thời gian chờ.'));
    xhr.send(form);
  }),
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
