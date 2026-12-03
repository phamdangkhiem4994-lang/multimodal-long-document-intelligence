import type {
  Answer, DocumentOutline, DocumentSummary, Page, UploadResult, HistoryItem, UploadJob, ModelRuntime,
  ModelJob, ModelActivation, AuthStatus, AuthSession, UserProfile, WorkspaceSummary,
  WorkspaceDetail, KnowledgeEntry, AppSettings, DashboardData, GlobalHistoryItem, WorkspaceQueryResponse, WorkspaceQueryEvent, WorkspaceQueryRound,
} from './contracts';

export class ApiError extends Error {
  constructor(message: string, public readonly status: number) {
    super(message);
    this.name = 'ApiError';
  }
}

async function requestResponse(path: string, options?: RequestInit): Promise<Response> {
  const headers = new Headers(options?.headers);
  const response = await fetch(`/api${path}`, {...options, headers});
  if (!response.ok) {
    if (response.status === 401 && !path.startsWith('/auth/')) window.dispatchEvent(new Event('mldi-session-expired'));
    const body = await response.json().catch(() => ({detail: 'Backend không phản hồi'}));
    throw new ApiError(typeof body.detail === 'string' ? body.detail : `Yêu cầu không hợp lệ (${response.status})`, response.status);
  }
  return response;
}
async function request<T>(path: string, options?: RequestInit): Promise<T> {
  return (await requestResponse(path, options)).json();
}

async function streamWorkspace(workspaceId: string, question: string, document_ids: string[], top_k: number,
  onEvent: (event: WorkspaceQueryEvent) => void, signal: AbortSignal): Promise<void> {
  const path = `/workspaces/${encodeURIComponent(workspaceId)}/query`;
  const options: RequestInit = {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question, document_ids, top_k}), signal,
  };
  let response: Response;
  try {
    response = await requestResponse(`${path}/stream`, options);
  } catch (error) {
    // A running older backend may not have the new streaming route yet.
    if (!(error instanceof ApiError && error.status === 404 && error.message === 'Not Found')) throw error;
    const data = await request<WorkspaceQueryResponse>(path, options);
    if (data.resolved_question) onEvent({type: 'context', resolved_question: data.resolved_question});
    for (const result of data.results) onEvent({type: 'result', result});
    onEvent({type: 'complete', synthesis: data.synthesis});
    return;
  }
  if (!response.body) throw new Error('Backend không trả về luồng kết quả.');
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let complete = false;
  function handleLine(line: string) {
    if (!line.trim()) return;
    const event = JSON.parse(line) as WorkspaceQueryEvent;
    if (event.type === 'error') throw new Error(event.error);
    if (event.type === 'complete') complete = true;
    onEvent(event);
  }
  try {
    while (true) {
      const {value, done} = await reader.read();
      buffer += decoder.decode(value, {stream: !done});
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';
      for (const line of lines) handleLine(line);
      if (done) break;
    }
    handleLine(buffer);
    if (!complete) throw new Error('Kết nối kết thúc trước khi tổng hợp xong.');
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
export const api = {
  authStatus: () => request<AuthStatus>('/auth/status'),
  enterGuestMode: () => request<{user: UserProfile}>('/auth/guest', {method: 'POST'}),
  register: (payload: {email: string; display_name: string; password: string}) =>
    request<AuthSession>('/auth/register', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)}),
  login: (payload: {email: string; password: string}) =>
    request<AuthSession>('/auth/login', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)}),
  logout: () => request<{status: string}>('/auth/logout', {method: 'POST'}),
  profile: () => request<UserProfile>('/profile'),
  updateProfile: (payload: {email: string; display_name: string; bio?: string; avatar?: string}) =>
    request<UserProfile>('/profile', {method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)}),
  updatePassword: (payload: {current_password: string; new_password: string}) =>
    request<{status: string}>('/profile/password', {method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)}),
  settings: () => request<AppSettings>('/settings'),
  saveSettings: (payload: Partial<AppSettings>) =>
    request<AppSettings>('/settings', {method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)}),
  dashboard: () => request<DashboardData>('/dashboard'),
  health: () => request<{status: string; mode: string}>('/health'),
  runtimeStatus: () => request<{contract_version: string; ocr_provider: string; ocr_language: string; layout_provider: string; vector_store_provider: string}>('/runtime/status'),
  storageUsage: () => request<{pdf_bytes: number; index_bytes: number; database_bytes: number}>('/settings/storage'),
  workspaces: () => request<WorkspaceSummary[]>('/workspaces'),
  workspace: (id: string) => request<WorkspaceDetail>(`/workspaces/${encodeURIComponent(id)}`),
  workspaceQueryHistory: (id: string, signal: AbortSignal) =>
    request<WorkspaceQueryRound[]>(`/workspaces/${encodeURIComponent(id)}/query/history`, {signal}),
  createWorkspace: (payload: {name: string; description: string}) =>
    request<WorkspaceDetail>('/workspaces', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)}),
  updateWorkspace: (id: string, payload: {name: string; description: string}) =>
    request<WorkspaceDetail>(`/workspaces/${encodeURIComponent(id)}`, {method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)}),
  deleteWorkspace: (id: string) => request(`/workspaces/${encodeURIComponent(id)}`, {method: 'DELETE'}),
  addWorkspaceDocument: (workspaceId: string, documentId: string) =>
    request<WorkspaceDetail>(`/workspaces/${encodeURIComponent(workspaceId)}/documents/${encodeURIComponent(documentId)}`, {method: 'POST'}),
  removeWorkspaceDocument: (workspaceId: string, documentId: string) =>
    request<WorkspaceDetail>(`/workspaces/${encodeURIComponent(workspaceId)}/documents/${encodeURIComponent(documentId)}`, {method: 'DELETE'}),
  knowledge: (search = '') => request<KnowledgeEntry[]>(`/knowledge?search=${encodeURIComponent(search)}`),
  createKnowledge: (payload: {title: string; content: string; document_id?: string | null; source_query_id?: string | null}) =>
    request<KnowledgeEntry>('/knowledge', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)}),
  updateKnowledge: (id: string, payload: {title: string; content: string}) =>
    request<KnowledgeEntry>(`/knowledge/${encodeURIComponent(id)}`, {method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)}),
  deleteKnowledge: (id: string) => request(`/knowledge/${encodeURIComponent(id)}`, {method: 'DELETE'}),
  allHistory: (search = '') => request<GlobalHistoryItem[]>(`/history?search=${encodeURIComponent(search)}&limit=250`),
  documents: (archived = false) => request<DocumentSummary[]>(`/documents?archived=${archived}`),
  outline: (id: string, signal: AbortSignal) => request<DocumentOutline>(`/documents/${id}/outline`, {signal}),
  history: (id: string) => request<HistoryItem[]>(`/documents/${id}/history`),
  archive: (id: string) => request(`/documents/${id}/archive`, {method: 'POST'}),
  restore: (id: string) => request(`/documents/${id}/restore`, {method: 'POST'}),
  submit: (file: File, onProgress?: (percent: number) => void, requestId?: string): Promise<UploadJob> => new Promise((resolve, reject) => {
    const form = new FormData();
    form.append('file', file);
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `/api/document-jobs${requestId ? `?request_id=${encodeURIComponent(requestId)}` : ''}`);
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
        if (xhr.status === 401) window.dispatchEvent(new Event('mldi-session-expired'));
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
  reindex: (documentId: string) => request<UploadJob>(`/documents/${encodeURIComponent(documentId)}/reindex`, {method: 'POST'}),
  page: (id: string, number: number) => request<Page>(`/documents/${id}/pages/${number}`),
  image: (id: string, number: number) => `/api/documents/${id}/pages/${number}/image`,
  evidenceImage: (id: string, evidenceId: string, queryId?: string | null) => `/api/documents/${encodeURIComponent(id)}/evidence/${encodeURIComponent(evidenceId)}/image${queryId ? `?query_id=${encodeURIComponent(queryId)}` : ''}`,
  pdf: (id: string) => `/api/documents/${id}/file`,
  pdfData: (id: string) => `/api/documents/${id}/pdf-data`,
  upload: (file: File) => { const form = new FormData(); form.append('file', file); return request<UploadResult>('/documents', {method: 'POST', body: form}); },
  query: (question: string, document_id: string, top_k = 5) => request<Answer>('/query', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question, document_id, top_k})
  }),
  queryWorkspace: (workspaceId: string, question: string, document_ids: string[], top_k = 5) => request<WorkspaceQueryResponse>(`/workspaces/${encodeURIComponent(workspaceId)}/query`, {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question, document_ids, top_k})
  }),
  streamWorkspace,
  modelRuntime: () => request<ModelRuntime>('/model-runtime'),
  downloadModelProfile: (profileId: string) => request<ModelJob>(`/model-profiles/${profileId}/download`, {method: 'POST'}),
  modelJob: (jobId: string) => request<ModelJob>(`/model-jobs/${jobId}`),
  activateModelProfile: (profileId: string) => request<ModelActivation>(`/model-profiles/${profileId}/activate`, {method: 'POST'})
};
