import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import { api } from './api';
import ChatAnswer from './ChatAnswer';
import OutlinePanel from './OutlinePanel';
import { useReaderChatResize } from './useReaderChatResize';
import type {
  Answer, DocumentOutline, DocumentSummary, Evidence, HistoryItem, ModelRuntime, SourceRef, UploadJob,
  GlobalHistoryItem,
} from './contracts';
const PDFViewer = lazy(() => import('./PDFViewer'));

function readingState(userId: string, id: string): {page?: number; question?: string; queryId?: string} {
  try {return JSON.parse(localStorage.getItem(`mldi-reading:${userId}:${id}`) || '{}');} catch {return {};}
}
const typeLabels: Record<string,string> = {text:'Văn bản',paragraph:'Đoạn văn',table:'Bảng',figure:'Hình',caption:'Chú thích',heading:'Tiêu đề',chart:'Biểu đồ',formula:'Công thức',page_image:'Trang ảnh'};
const visualTypes = new Set(['page_image','figure','chart','table','formula']);
const operationLabels: Record<string,string> = {subtract:'Hiệu',relative_growth:'Tăng trưởng tương đối'};
const unitLabels: Record<string,string> = {percent:'%',percentage_point:'điểm phần trăm'};

function uploadStageLabel(job: UploadJob): string {
  const count = typeof job.completed === 'number' && typeof job.total === 'number' && job.total > 0
    ? ` ${Math.min(job.completed, job.total)}/${job.total}` : '';
  if (job.stage === 'parsing' && job.phase === 'pages') return `Phân tích trang${count}…`;
  if (job.stage === 'indexing' && job.phase === 'text') return `Tạo embedding văn bản${count}…`;
  if (job.stage === 'indexing' && job.phase === 'visual') return `Tạo embedding hình ảnh${count}…`;
  const labels: Record<string, string> = {
    queued: 'Đang chờ lượt xử lý…', parsing: 'Đang phân tích tài liệu…',
    indexing: 'Đang lập chỉ mục…', saving: 'Đang lưu chỉ mục…',
  };
  return labels[job.stage] || 'Đang xử lý…';
}

function ChatIcon({kind}: {kind: 'bot' | 'user' | 'copy' | 'note' | 'send'}) {
  return <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    {kind === 'bot' && <><rect x="4" y="7" width="16" height="13" rx="4"/><path d="M12 7V3m-2 0h4M4 13H2m18 0h2M8 12h.01M16 12h.01M9 16h6"/></>}
    {kind === 'user' && <><circle cx="12" cy="8" r="3.5"/><path d="M5 20v-2a7 7 0 0 1 14 0v2"/></>}
    {kind === 'copy' && <><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/></>}
    {kind === 'note' && <><path d="M5 4h14v16l-7-4-7 4z"/><path d="M9 8h6m-6 3h6"/></>}
    {kind === 'send' && <><path d="m4 11 16-7-7 16-2-7-7-2Z"/><path d="m11 13 9-9"/></>}
  </svg>;
}

interface DocumentWorkspaceProps {
  userId: string;
  onSaveAnswer: (payload: {title: string; content: string; document_id?: string | null; source_query_id?: string | null}) => void;
  onDataChanged: () => void;
  historySelection: GlobalHistoryItem | null;
  openDocumentId: string | null;
  defaultTopK: number;
  initialArchived: boolean;
  autoSaveNotes: boolean;
  readerZoom: number;
  restoreReadingPage: boolean;
  uploadFile: File | null;
  onUploadHandled: (file: null) => void;
  onUploadBusyChange: (busy: boolean) => void;
  externalUploadBusy?: boolean;
}

export function DocumentWorkspace({userId, onSaveAnswer, onDataChanged, historySelection, openDocumentId, defaultTopK, initialArchived, autoSaveNotes, readerZoom, restoreReadingPage, uploadFile, onUploadHandled, onUploadBusyChange, externalUploadBusy = false}: DocumentWorkspaceProps) {
  const chatResize = useReaderChatResize(userId);
  const uploadJobKey = `mldi-upload-job:${userId}`;
  const selectedDocumentKey = `mldi-selected-document:${userId}`;
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [selected, setSelected] = useState<DocumentSummary | null>(null);
  const [outlineResult, setOutlineResult] = useState<{id: string; result: DocumentOutline | null} | null>(null);
  const [sidebarTab, setSidebarTab] = useState<'outline' | 'documents' | null>(null);
  const [outlineJump, setOutlineJump] = useState(0);
  const selectedId = selected?.document_id;
  const outline = outlineResult?.id === selectedId ? outlineResult : null;
  const sidebarView = selectedId ? sidebarTab ?? (outline?.result?.entries.length ? 'outline' : 'documents') : 'documents';
  const [pageNumber, setPageNumber] = useState(1);
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [highlight, setHighlight] = useState<Evidence | null>(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [libraryError, setLibraryError] = useState('');
  const [notice, setNotice] = useState('');
  const [search, setSearch] = useState('');
  const [archivedView, setArchivedView] = useState(initialArchived);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [pendingPrompt, setPendingPrompt] = useState('');
  const [visibleTurns, setVisibleTurns] = useState(8);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [scrollRequest, setScrollRequest] = useState({target: '', version: 0});
  const conversationBody = useRef<HTMLDivElement>(null);
  function requestChatScroll(target = '') {
    setScrollRequest(previous => ({target, version: previous.version + 1}));
  }
  const [jobId, setJobId] = useState<string | null>(() => localStorage.getItem(uploadJobKey));
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [jobProgress, setJobProgress] = useState<UploadJob | null>(null);
  const [warnings, setWarnings] = useState<number[]>([]);
  const [modelRuntime, setModelRuntime] = useState<ModelRuntime | null>(null);
  const [modelJobId, setModelJobId] = useState<string | null>(null);
  const [modelBusy, setModelBusy] = useState('');
  const [modelNotice, setModelNotice] = useState('');
  const [modelError, setModelError] = useState('');
  const [mobilePanel, setMobilePanel] = useState<'library' | 'viewer' | 'conversation'>('library');
  const [conversationTab, setConversationTab] = useState<'answer' | 'history'>('answer');
  const [uploadName, setUploadName] = useState('');
  const initialSelection = useRef(false);
  const pendingHistory = useRef(historySelection);
  const queryToken = useRef(0);

  function stopTracking() {
    localStorage.removeItem(uploadJobKey); setJobId(null); setJobProgress(null); setBusy('');
    setNotice('Đã đóng theo dõi. Tác vụ trên backend có thể vẫn đang xử lý.');
  }

  function selectDocument(document: DocumentSummary) {
    queryToken.current++;
    const saved = readingState(userId, document.document_id);
    setSelected(document); setPageNumber(Math.max(1, Math.min(document.page_count, restoreReadingPage ? saved.page || 1 : 1))); setAnswer(null); setHighlight(null); setError('');
    setQuestion(saved.question || ''); setNotice(''); setWarnings([]);
    setHistory([]); setPendingPrompt(''); setVisibleTurns(8); setCopiedId(null);
    setConversationTab('answer');
    setMobilePanel('conversation');
    setSidebarTab(null);
    setOutlineJump(0);
  }
  useEffect(() => {
    if (!selectedId) return;
    const controller = new AbortController();
    api.outline(selectedId, controller.signal).then(result => {
      if (!controller.signal.aborted) setOutlineResult({id: selectedId, result});
    }).catch(() => {
      if (!controller.signal.aborted) setOutlineResult({id: selectedId, result: null});
    });
    return () => controller.abort();
  }, [selectedId]);
  useEffect(() => () => {queryToken.current++;}, []);
  useEffect(() => {
    onUploadBusyChange(uploadProgress !== null || !!jobId);
  }, [uploadProgress, jobId, onUploadBusyChange]);
  useEffect(() => {
    if (!uploadFile) return;
    if (busy || jobId || uploadProgress !== null) return;
    if (archivedView) {setArchivedView(false); return;}
    onUploadHandled(null);
    setMobilePanel('library');
    void upload(uploadFile);
  }, [uploadFile, archivedView, busy, jobId, uploadProgress]);
  useEffect(() => {
    if(window.matchMedia('(max-width: 850px)').matches) window.scrollTo(0, 0);
  }, [mobilePanel]);
  useEffect(() => {
    api.modelRuntime().then(setModelRuntime).catch(e => setModelError(e.message));
  }, []);
  useEffect(() => {
    if(!modelJobId) return;
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    async function pollModel() {
      try {
        const job = await api.modelJob(modelJobId!);
        if(!active) return;
        if(job.stage === 'ready') {
          setModelRuntime(await api.modelRuntime()); setModelJobId(null); setModelBusy('');
          setModelNotice('Tải model xong. Có thể chuyển sang profile này.'); return;
        }
        if(job.stage === 'failed') {
          setModelJobId(null); setModelBusy(''); setModelError(job.error || 'Không tải được model.'); return;
        }
        setModelBusy('Đang tải model về máy…');
      } catch(e) {if(active) {setModelJobId(null); setModelBusy(''); setModelError((e as Error).message); return;}}
      if(active) timer = setTimeout(pollModel, 1200);
    }
    void pollModel();
    return () => {active = false; clearTimeout(timer);};
  }, [modelJobId]);
  useEffect(() => {
    let active = true;
    api.documents(archivedView).then(d => {if(active) {
      setLibraryError('');
      setDocuments(d);
      if(!initialSelection.current) {
        initialSelection.current = true;
        const last = d.find(doc => doc.document_id === (historySelection?.document_id || openDocumentId || localStorage.getItem(selectedDocumentKey)));
        if(last) {
          selectDocument(last);
          if (historySelection) {
            setHistory([historySelection]);
            setAnswer(historySelection.answer);
            setPageNumber(historySelection.answer.pages[0] || 1);
            const focus = historySelection.focus_evidence;
            if (focus?.document_id === last.document_id && focus.bbox && focus.page >= 1 && focus.page <= last.page_count) {
              setPageNumber(focus.page);
              setHighlight(focus);
              setMobilePanel('viewer');
            }
          }
        }
      }
    }}).catch(e => {if(active) setLibraryError((e as Error).message);});
    queryToken.current++;
    setSelected(null); setHistory([]); setAnswer(null); setHighlight(null);
    return () => {active = false;};
  }, [archivedView]);
  useEffect(() => {
    let active = true;
    const selectionToken = queryToken.current;
    if(selected) api.history(selected.document_id).then(h => {if(active && queryToken.current === selectionToken) {
      const saved = readingState(userId, selected.document_id);
      const requested = pendingHistory.current;
      pendingHistory.current = null;
      if (requested?.document_id === selected.document_id && requested.focus_evidence) {
        const index = h.findIndex(item => item.query_id === requested.query_id);
        const turns = index < 0 ? [requested, ...h] : h.map(item => item.query_id === requested.query_id ? requested : item);
        setHistory(turns);
        setAnswer(requested.answer);
        setVisibleTurns(Math.max(8, index + 1));
        requestChatScroll(requested.query_id);
        return;
      }
      setHistory(h);
      const previous = h.find(item => item.query_id === (requested?.document_id === selected.document_id ? requested.query_id : saved.queryId));
      if(previous) {
        setAnswer(previous.answer);
        if (requested?.document_id === selected.document_id) {
          setVisibleTurns(Math.max(8, h.indexOf(previous) + 1));
          requestChatScroll(previous.query_id);
        } else requestChatScroll();
      } else requestChatScroll();
    }}).catch(e => {if(active) setError(e.message);});
    return () => {active = false;};
  }, [selected]);
  useEffect(() => {
    if(!jobId) return;
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const job = await api.job(jobId!);
        if(!active) return;
        setJobProgress(job);
        if(['ready','partial','failed'].includes(job.stage)) {
          if(job.stage === 'failed') {
            localStorage.removeItem(uploadJobKey); setJobId(null); setJobProgress(null); setBusy('');
            setError(job.error || 'Không xử lý được tài liệu.'); return;
          }
          if(job.result) {
            const docs = await api.documents();
            if(!active) return;
            localStorage.removeItem(uploadJobKey); setJobId(null); setJobProgress(null); setBusy(''); setError('');
            setArchivedView(false); setDocuments(docs); selectDocument(job.result); onDataChanged();
            setMobilePanel('viewer');
            setWarnings(job.result.warnings.map(w => w.page));
            setNotice(job.stage === 'partial' ? 'Tài liệu xử lý một phần. Kiểm tra các trang bên dưới.' : 'Tài liệu đã sẵn sàng.');
          }
          return;
        }
        setBusy(uploadStageLabel(job));
      } catch(e) {if(active) {setBusy(''); setError(`Không đọc được trạng thái: ${(e as Error).message}. Đang thử lại…`);}}
      if(active) timer = setTimeout(poll, 1000);
    }
    void poll();
    return () => {active = false; clearTimeout(timer);};
  }, [jobId]);
  useEffect(() => {
    if(!selected) return;
    const saved = readingState(userId, selected.document_id);
    localStorage.setItem(selectedDocumentKey, selected.document_id);
    localStorage.setItem(`mldi-reading:${userId}:${selected.document_id}`, JSON.stringify({page:pageNumber, question,
      queryId:answer?.query_id || saved.queryId}));
  }, [selected, pageNumber, question, answer]);

  useEffect(() => {
    if (!scrollRequest.version || conversationTab !== 'answer') return;
    const frame = requestAnimationFrame(() => {
      const body = conversationBody.current;
      if (!body) return;
      const target = scrollRequest.target
        ? Array.from(body.querySelectorAll<HTMLElement>('[data-query-id]')).find(node => node.dataset.queryId === scrollRequest.target)
        : null;
      body.scrollTop = target
        ? body.scrollTop + target.getBoundingClientRect().top - body.getBoundingClientRect().top - 12
        : body.scrollHeight;
    });
    return () => cancelAnimationFrame(frame);
  }, [scrollRequest, conversationTab]);

  async function upload(file?: File) {
    if (!file) return;
    if (externalUploadBusy) {setError('Workspace đang tải và xử lý PDF.'); return;}
    setUploadName(file.name);
    setBusy('Đang tải PDF lên…'); setUploadProgress(0); setJobProgress(null); setError(''); setNotice('');
    try {
      const job = await api.submit(file, percent => {
        setUploadProgress(percent);
        if (percent === 100) setBusy('Đã truyền xong PDF · đang đợi backend xác nhận…');
      });
      setUploadProgress(null); setBusy('Đã tải PDF lên · đang chờ xử lý…');
      localStorage.setItem(uploadJobKey, job.job_id); setJobId(job.job_id);
    } catch (e) { setError((e as Error).message); setUploadProgress(null); setBusy(''); }
  }
  async function ask() {
    if (!selected || !question.trim() || busy || jobId || archivedView) return;
    setConversationTab('answer');
    const token = ++queryToken.current;
    const documentId = selected.document_id;
    const prompt = question.trim();
    setBusy('Đang truy xuất bằng chứng…'); setError(''); setHighlight(null);
    setPendingPrompt(prompt); setQuestion(''); setCopiedId(null);
    requestChatScroll();
    try {
      const result = await api.query(prompt, documentId, defaultTopK);
      if (queryToken.current !== token) return;
      const turn: HistoryItem = {query_id: result.query_id || 'local-' + token, question: prompt, answer: result, created_at: new Date().toISOString()};
      setAnswer(result);
      setHistory(previous => [turn, ...previous.filter(item => item.query_id !== turn.query_id)]);
      setPendingPrompt('');
      requestChatScroll(turn.query_id);
      onDataChanged();
      if (autoSaveNotes && result.grounding_status === 'grounded') {
        onSaveAnswer({title: prompt.slice(0, 160), content: `${result.answer}\n\nTài liệu: ${selected.title}\nTrang nguồn: ${result.pages.join(', ') || 'Chưa xác định'}`, document_id: documentId, source_query_id: result.query_id});
      }
      try {
        const updatedHistory = await api.history(documentId);
        if (queryToken.current === token) setHistory(
          updatedHistory.some(item => item.query_id === turn.query_id) ? updatedHistory : [turn, ...updatedHistory]
        );
      } catch (e) {
        if (queryToken.current === token) setError(`Đã trả lời nhưng chưa tải được lịch sử: ${(e as Error).message}`);
      }
    } catch (e) {
      if (queryToken.current === token) {
        setError((e as Error).message); setQuestion(prompt); setPendingPrompt('');
      }
    } finally {
      if (queryToken.current === token) setBusy('');
    }
  }
  async function downloadProfile(profileId: string) {
    setModelError(''); setModelNotice(''); setModelBusy('Đang chuẩn bị tải model…');
    try { const job = await api.downloadModelProfile(profileId); setModelJobId(job.job_id); }
    catch(e) {setModelBusy(''); setModelError((e as Error).message);}
  }
  async function activateProfile(profileId: string) {
    setModelError(''); setModelNotice(''); setModelBusy('Đang chuyển model và cập nhật chỉ mục…');
    try {
      const result = await api.activateModelProfile(profileId);
      setModelRuntime(await api.modelRuntime());
      setModelNotice(result.reindexed_documents ? `Đã chuyển profile và lập lại chỉ mục ${result.reindexed_documents} tài liệu.` : 'Đã chuyển profile.');
    } catch(e) {setModelError((e as Error).message);} finally {setModelBusy('');}
  }
  async function moveDocument() {
    if(!selected) return;
    setBusy(archivedView ? 'Đang khôi phục…' : 'Đang chuyển vào lưu trữ…'); setError('');
    try {
      if(archivedView) await api.restore(selected.document_id); else await api.archive(selected.document_id);
      setDocuments(await api.documents(archivedView)); setSelected(null); setAnswer(null); setHistory([]); setHighlight(null); onDataChanged();
      setMobilePanel('library');
      setNotice(archivedView ? 'Đã khôi phục tài liệu.' : 'Đã chuyển tài liệu vào lưu trữ. Có thể khôi phục bất kỳ lúc nào.');
    } catch(e) {setError((e as Error).message);} finally {setBusy('');}
  }
  function locate(evidence: Evidence) {
    const document = documents.find(d => d.document_id === evidence.document_id);
    if (!document) return;
    if (selected?.document_id !== document.document_id) setSelected(document);
    setPageNumber(evidence.page); setHighlight(evidence);
    setMobilePanel('viewer');
  }
  function locateSource(answer: Answer, source: SourceRef) {
    const evidence = answer.evidence.find(item => item.evidence_id === source.evidence_id && (!source.document_id || item.document_id === source.document_id));
    if(!evidence) return;
    locate({...evidence, page: source.page ?? evidence.page, bbox: source.bbox ?? evidence.bbox ?? null});
  }

  const activeProgress = uploadProgress !== null ? uploadProgress
    : jobId && jobProgress && typeof jobProgress.total === 'number' && jobProgress.total > 0
      && typeof jobProgress.completed === 'number'
      ? Math.max(0, Math.min(100, Math.round(jobProgress.completed * 100 / jobProgress.total))) : null;
  const uploadSteps = ['Tải PDF', 'Phân tích', 'Lập chỉ mục', 'Lưu kết quả'];
  const currentUploadStep = uploadProgress !== null || !jobProgress ? 0
    : jobProgress.stage === 'queued' || jobProgress.stage === 'parsing' ? 1
    : jobProgress.stage === 'indexing' ? 2 : 3;

  function renderUserMessage(prompt: string) {
    return <div className="chat-user"><p>{prompt}</p><span className="chat-avatar chat-person" aria-hidden="true"><ChatIcon kind="user"/></span></div>;
  }

  function renderTurn(turn: HistoryItem) {
    const answer = turn.answer;
  // The retriever returns extra candidates for reasoning; only the selected
  // evidence IDs support the displayed answer. Keep the other candidates
  // available for inspection without presenting them as verified citations.
  const rawAnswerEvidenceIds: unknown = answer?.metadata?.answer_evidence_ids;
  const citedIds = new Set<string>(
    Array.isArray(rawAnswerEvidenceIds)
      ? rawAnswerEvidenceIds.filter((id: unknown): id is string => typeof id === 'string')
      : [],
  );
  const citedEvidence = answer?.grounding_status === 'grounded'
    ? answer.evidence.filter(item => citedIds.has(item.evidence_id)) : [];
  const additionalEvidence = answer?.evidence.filter(item => !citedEvidence.includes(item)) || [];
  const renderEvidence = (e: Evidence, index: number) => <button className="evidence" key={`${e.document_id}:${e.evidence_id}`} onClick={() => locate(e)}>
    {visualTypes.has(e.type) && <img className="evidence-thumbnail" src={api.evidenceImage(e.document_id, e.evidence_id, turn.query_id)} alt={e.caption || `Bằng chứng trang ${e.page}`} loading="lazy"/>}
    <div className="chat-source-content"><div className="chat-source-meta"><b>{index + 1}</b><small>Trang {e.page}</small><span>{typeLabels[e.type] || e.type}</span></div><p>{e.caption || e.content || 'Vùng hình ảnh'}</p></div><span className="chat-source-locate" aria-label="Xem trên trang">⌖</span>
  </button>;

    return <article className="chat-turn" key={turn.query_id} data-query-id={turn.query_id}>
      {renderUserMessage(turn.question)}
      <div className="chat-assistant">
        <span className="chat-avatar chat-bot" aria-hidden="true"><ChatIcon kind="bot"/></span>
        <div className="chat-reply">
          <strong className="chat-name">AI</strong>
          <ChatAnswer text={answer.answer}/><p className="subtle">{answer.grounding_status === 'unsupported' ? 'Chưa tìm thấy bằng chứng phù hợp.'
            : answer.metadata?.synthesis?.status === 'partial' ? 'Tìm được bằng chứng cho một phần câu hỏi.'
            : answer.metadata?.synthesis?.status === 'supported'
              ? (answer.metadata.synthesis.calculations.length ? 'Đã kiểm tra bằng chứng và phép tính có cấu trúc.' : 'Có nguồn cho từng vế của câu hỏi.')
              : 'Có bằng chứng truy xuất; chưa phải kiểm chứng ngữ nghĩa.'}</p>
          {answer.metadata?.synthesis && <details className="chat-synthesis"><summary>Kiểm chứng chi tiết · {answer.metadata.synthesis.claims.length} ý</summary><section className="synthesis" aria-label="Dẫn chứng cho câu trả lời">
            <div className="synthesis-heading"><h3>Kiểm chứng · {answer.metadata.synthesis.claims.length} ý</h3><small>{answer.metadata.synthesis.status === 'supported' ? 'Đủ bằng chứng' : answer.metadata.synthesis.status === 'partial' ? 'Có bằng chứng một phần' : 'Chưa đủ bằng chứng'}</small></div>
            {answer.metadata.synthesis.claims.map(claim => {
              const synthesis = answer.metadata!.synthesis!;
              const calculations = synthesis.calculations.filter(calc => claim.calculation_ids.includes(calc.calculation_id));
              const factIds = new Set(calculations.flatMap(calc => calc.operand_fact_ids));
              const facts = synthesis.facts.filter(fact => factIds.has(fact.fact_id));
              const sources = facts.length ? facts.flatMap(fact => fact.source_refs) : claim.source_refs;
              const requested = synthesis.requirements.find(requirement => requirement.requirement_id === claim.requirement_id);
              return <article className="synthesis-claim" key={claim.claim_id}>
                <div className="claim-title"><strong>{claim.text || requested?.question_text || 'Yêu cầu chưa được chứng minh'}</strong><small>{claim.status === 'supported' ? 'Đã chứng minh' : claim.reason || 'Thiếu bằng chứng'}</small></div>
                {calculations.map(calc => <div className="calculation" key={calc.calculation_id}>
                  <span>{operationLabels[calc.operation] || calc.operation}</span>
                  <strong>{calc.result}{calc.unit ? ` ${unitLabels[calc.unit] || calc.unit}` : ''}</strong>
                </div>)}
                {facts.length > 0 && <div className="facts">{facts.map(fact => <div className="fact" key={fact.fact_id}>
                  <span>{fact.metric}{fact.period ? ` · ${fact.period}` : ''}</span>
                  <strong>{fact.value}{fact.unit ? ` ${unitLabels[fact.unit] || fact.unit}` : ''}</strong>
                </div>)}</div>}
                {sources.length > 0 && <div className="source-links">{sources.map((source, index) => {
                  const exists = answer.evidence.some(item => item.evidence_id === source.evidence_id && (!source.document_id || item.document_id === source.document_id));
                  return <button key={`${source.evidence_id}:${source.row_index ?? 'e'}:${source.column_index ?? 'e'}:${index}`} disabled={!exists} onClick={() => locateSource(answer, source)}>
                    Trang {source.page ?? '–'}{source.header ? ` · ${source.header}` : ''}{source.raw_value ? ` · ${source.raw_value}` : ''}
                  </button>;
                })}</div>}
              </article>;
            })}
          </section></details>}
          {citedEvidence.length > 0 && <section className="chat-sources" aria-label="Bằng chứng được trích dẫn">
            <h3>Nguồn tham khảo ({citedEvidence.length})</h3>
            {citedEvidence.map(renderEvidence)}
          </section>}
          {additionalEvidence.length > 0 && <details className="retrieval-extra">
            <summary>Ngữ cảnh truy xuất thêm · {additionalEvidence.length}</summary>
            <p className="subtle">Các đoạn này được tìm thấy khi truy xuất nhưng chưa được xác nhận là nguồn cho câu trả lời.</p>
            {additionalEvidence.map(renderEvidence)}
          </details>}
          <div className="chat-actions">
            <button type="button" title="Sao chép câu trả lời" onClick={async () => {
              try { await navigator.clipboard.writeText(answer.answer); setCopiedId(turn.query_id); }
              catch { setError('Không sao chép được câu trả lời.'); }
            }}><ChatIcon kind="copy"/>{copiedId === turn.query_id ? 'Đã sao chép' : 'Sao chép'}</button>
            <button type="button" onClick={() => onSaveAnswer({
              title: turn.question.trim().slice(0, 160) || 'Câu trả lời đã lưu',
              content: `${answer.answer}\n\nTài liệu: ${selected?.title || ''}\nTrang nguồn: ${answer.pages.join(', ') || 'Chưa xác định'}`,
              document_id: selected?.document_id, source_query_id: answer.query_id,
            })}><ChatIcon kind="note"/>Lưu sổ tay</button>
          </div>
        </div>
      </div>
    </article>;
  }

  return <>
    <div className="legacy-workspace-heading"><div><strong>Không gian tài liệu</strong><span className="subtle">Đọc PDF, hỏi đáp và kiểm tra nguồn.</span></div></div>
    <nav className="mobile-workspace-nav" aria-label="Chuyển khu vực làm việc">
      <button type="button" aria-pressed={mobilePanel === 'library'} onClick={() => setMobilePanel('library')}>{sidebarView === 'outline' ? 'Mục lục' : 'Tài liệu'}</button>
      <button type="button" aria-pressed={mobilePanel === 'viewer'} onClick={() => setMobilePanel('viewer')}>Đọc PDF</button>
      <button type="button" aria-pressed={mobilePanel === 'conversation'} onClick={() => setMobilePanel('conversation')}>Hỏi đáp</button>
    </nav>
    {(uploadProgress !== null || jobId) && <section className="reader-upload-status" aria-label="Tiến độ tài liệu">
      <div className="reader-upload-title"><strong>{jobProgress?.filename || uploadName || 'Tài liệu đang xử lý'}</strong><small role="status">{busy || 'Đang kết nối backend…'}</small></div>
      <ol className="reader-upload-steps">{uploadSteps.map((label, index) => <li key={label} data-state={index < currentUploadStep ? 'done' : index === currentUploadStep ? 'current' : 'pending'}><span>{index < currentUploadStep ? '✓' : index + 1}</span>{label}</li>)}</ol>
      {activeProgress !== null && <div className="reader-upload-meter"><div className="upload-progress-track" role="progressbar" aria-label={uploadProgress !== null ? 'Tiến độ tải file' : 'Tiến độ bước xử lý'} aria-valuemin={0} aria-valuemax={100} aria-valuenow={activeProgress}><div className="upload-progress-fill" style={{width: `${activeProgress}%`}}/></div><small>{activeProgress}%</small></div>}
      {jobId && jobProgress?.elapsed_seconds !== undefined && <small className="upload-elapsed">{jobProgress.elapsed_seconds} giây</small>}
      {jobId && <button type="button" onClick={stopTracking}>Đóng theo dõi</button>}
    </section>}
    <main ref={chatResize.workspaceRef} style={chatResize.style}
      className={`workspace workspace-panel-${mobilePanel}${chatResize.resizing ? ' workspace-chat-resizing' : ''}`}>
      <aside ref={chatResize.libraryRef} className="library">
        {selected ? <div className="reader-sidebar-tabs" role="group" aria-label="Thanh bên tài liệu">
          <button type="button" aria-pressed={sidebarView === 'outline'} onClick={() => setSidebarTab('outline')}>Mục lục</button>
          <button type="button" aria-pressed={sidebarView === 'documents'} onClick={() => setSidebarTab('documents')}>Tài liệu</button>
        </div> : <h2>Tài liệu</h2>}
        {libraryError && <p role="alert" className="error">Không tải được thư viện: {libraryError}</p>}
        {error && <p role="alert" className="error">{error}</p>}
        {sidebarView === 'outline' && (outline?.result?.entries.length
          ? <OutlinePanel key={selectedId} entries={outline.result.entries} page={pageNumber}
            onPage={page => {setPageNumber(page); setHighlight(null); setOutlineJump(version => version + 1); setMobilePanel('viewer');}}/>
          : <p className="subtle" role="status">{!outline ? 'Đang đọc mục lục…'
            : !outline.result ? 'Không tải được mục lục của PDF này.' : 'PDF này chưa có mục lục để điều hướng.'}</p>)}
        <div hidden={sidebarView !== 'documents'}>
        <label className={`upload ${busy ? 'disabled' : ''}`}>+ Tải PDF lên
          <input aria-label="Tải PDF lên" type="file" accept="application/pdf" disabled={!!busy || !!jobId || archivedView || externalUploadBusy}
            onChange={e => { void upload(e.target.files?.[0]); e.target.value = ''; }}/>
        </label>
        <p className="subtle">Báo cáo, paper, luận văn và tài liệu kỹ thuật.</p>
        {!modelRuntime && modelError && <p role="alert" className="error">Không tải được cấu hình model: {modelError}</p>}
        {modelRuntime && <details className="model-manager">
          <summary>Mô hình · {modelRuntime.active_profile || 'tùy chỉnh'}</summary>
          <p className="subtle">Gợi ý: <strong>{modelRuntime.recommended_profile}</strong> · RAM {modelRuntime.hardware.ram_gb} GB{modelRuntime.hardware.vram_gb ? ` · VRAM ${modelRuntime.hardware.vram_gb} GB` : ''}</p>
          <p className="subtle">Visual: <strong>{modelRuntime.visual_embedding_provider}</strong></p>
          <p className="subtle">VLM: <strong>{modelRuntime.vlm_provider}</strong>{modelRuntime.vlm_model && modelRuntime.vlm_provider !== 'none' ? ` · ${modelRuntime.vlm_model}` : ''}</p>
          {modelRuntime.can_manage_profiles === false && <p className="subtle">Mô hình được quản lý bởi tài khoản đầu tiên trên máy.</p>}
          {modelRuntime.can_manage_profiles !== false && modelRuntime.profiles.map(profile => <div className="model-profile" key={profile.id}>
            <div><strong>{profile.label}</strong>{profile.id === modelRuntime.recommended_profile && <small>Khuyên dùng</small>}</div>
            <p>{profile.description}</p>
            <button disabled={!!modelBusy || !!modelJobId || profile.id === modelRuntime.active_profile}
              onClick={() => profile.installed ? void activateProfile(profile.id) : void downloadProfile(profile.id)}>
              {profile.id === modelRuntime.active_profile ? 'Đang dùng' : profile.installed ? 'Dùng profile' : `Tải ~${profile.download_size_mb} MB`}
            </button>
          </div>)}
          {(modelBusy || modelNotice) && <p className="model-status">{modelBusy || modelNotice}</p>}
          {modelError && <p className="error">{modelError}</p>}
        </details>}
        <input className="search" aria-label="Tìm tài liệu" placeholder="Tìm tên tài liệu…" value={search} onChange={e => setSearch(e.target.value)}/>
        <div className="library-tabs"><button disabled={!!busy || !!jobId} aria-pressed={!archivedView} onClick={() => setArchivedView(false)}>Thư viện</button><button disabled={!!busy || !!jobId} aria-pressed={archivedView} onClick={() => setArchivedView(true)}>Lưu trữ</button></div>
        {documents.filter(d => d.title.toLocaleLowerCase('vi').includes(search.toLocaleLowerCase('vi'))).map(d => <button disabled={!!busy || !!jobId || !!uploadFile} key={d.document_id} className={`document ${selected?.document_id === d.document_id ? 'selected' : ''}`}
          onClick={() => selectDocument(d)}><strong>{d.title}</strong><small>{d.page_count} trang · {d.status === 'partial' ? 'Cần kiểm tra' : 'Sẵn sàng'}</small></button>)}
        {!documents.length && <p className="empty">{archivedView ? 'Chưa có tài liệu lưu trữ.' : 'Tải tài liệu đầu tiên để bắt đầu.'}</p>}
        {documents.length > 0 && !documents.some(d => d.title.toLocaleLowerCase('vi').includes(search.toLocaleLowerCase('vi'))) && <p className="empty">Không có tài liệu khớp tên.</p>}
        {selected && <button className="archive-action" disabled={!!busy || !!jobId} onClick={() => void moveDocument()}>{archivedView ? 'Khôi phục tài liệu' : 'Chuyển vào lưu trữ'}</button>}
        </div>
      </aside>
      <section className="viewer" aria-label="Trang tài liệu">
        <nav><span>{selected?.title || 'Xem tài liệu'}</span>{selected && <a href={api.pdf(selected.document_id)} target="_blank" rel="noreferrer">Mở PDF gốc ↗</a>}</nav>
        {(answer || history.length > 0) && <button type="button" className="mobile-return-answer" onClick={() => setMobilePanel('conversation')}>← Quay lại câu trả lời</button>}
        {selected ? <>
          <Suspense fallback={<p className="subtle">Đang mở trình đọc PDF…</p>}><PDFViewer document={selected} pageNumber={pageNumber} highlight={highlight} defaultZoom={readerZoom} outlineJump={outlineJump} onPage={n => {setPageNumber(n); setHighlight(null);}}/></Suspense>
        </> : <div className="empty viewer-empty"><h1>Đọc tài liệu cùng bằng chứng</h1><p>Chọn PDF bên trái. Khi có câu trả lời, bấm vào bằng chứng để xem vùng nguồn.</p></div>}
      </section>
      <section className="conversation" id={chatResize.chatId}>
        <div className="conversation-resizer" {...chatResize.handle}/>
        <div className="conversation-top"><h2>Hỏi đáp AI</h2><p className="subtle">{selected ? selected.title : 'Chọn tài liệu để bắt đầu'}</p>
          <div className="conversation-tabs" aria-label="Chế độ hỏi đáp"><button type="button" aria-pressed={conversationTab === 'answer'} onClick={() => setConversationTab('answer')}>Hỏi đáp AI</button><button type="button" aria-pressed={conversationTab === 'history'} onClick={() => setConversationTab('history')}>Lịch sử <span>{history.length}</span></button></div></div>
        <div className="conversation-body" ref={conversationBody}>
        <div role="status" aria-live="polite">{!jobId && uploadProgress === null ? busy || notice : notice}</div>
        {warnings.length > 0 && <div className="warning-pages">Trang cần kiểm tra: {warnings.map(n => <button key={n} onClick={() => {setPageNumber(n); setHighlight(null); setMobilePanel('viewer');}}>{n}</button>)}</div>}
        {error && <p role="alert" className="error">{error}</p>}
        {conversationTab === 'answer' && !history.length && !pendingPrompt && !busy && <div className="conversation-empty"><span aria-hidden="true">?</span><h3>{selected ? 'Bạn muốn tìm hiểu điều gì?' : 'Chưa mở tài liệu'}</h3><p>{selected ? 'Đặt câu hỏi để tìm nội dung và kiểm tra bằng chứng trong PDF.' : 'Mở một PDF từ thư viện hoặc tải tài liệu mới.'}</p></div>}
        {conversationTab === 'answer' && <>
          {history.length > visibleTurns && <button type="button" className="chat-older" onClick={() => setVisibleTurns(count => count + 8)}>Xem thêm câu hỏi trước ({history.length - visibleTurns})</button>}
          {history.slice(0, visibleTurns).reverse().map(renderTurn)}
          {pendingPrompt && <article className="chat-turn">
            {renderUserMessage(pendingPrompt)}
            <div className="chat-assistant"><span className="chat-avatar chat-bot" aria-hidden="true"><ChatIcon kind="bot"/></span><div className="chat-reply"><strong className="chat-name">AI</strong><p className="chat-thinking" role="status"><span/>Đang tìm bằng chứng trong tài liệu…</p></div></div>
          </article>}
        </>}
        {conversationTab === 'answer' && highlight && <section className="evidence-detail"><h3>{typeLabels[highlight.type] || highlight.type} · trang {highlight.page}</h3>
          {highlight.caption && <strong>{highlight.caption}</strong>}<p>{highlight.content || 'Bằng chứng hình ảnh: xem vùng được tô trên PDF.'}</p>
          <button onClick={() => setHighlight(null)}>Đóng chi tiết</button></section>}
        {conversationTab === 'history' && <section className="history"><h3>Lịch sử hỏi đáp · {history.length}</h3>{history.length === 0 && <p className="subtle">Chưa có câu hỏi cho tài liệu này.</p>}
          {history.map(h => <button disabled={!!busy} key={h.query_id} onClick={() => {setAnswer(h.answer); setHighlight(null); setConversationTab('answer'); setVisibleTurns(count => Math.max(count, history.indexOf(h) + 1)); requestChatScroll(h.query_id);}}><strong>{h.question}</strong><small>{new Date(h.created_at).toLocaleString('vi-VN')}</small></button>)}</section>}
        </div>
        <form className="conversation-composer" onSubmit={e => {e.preventDefault(); void ask();}}><textarea aria-label="Câu hỏi" placeholder="Đặt câu hỏi về tài liệu…" value={question} onChange={e => setQuestion(e.target.value)} disabled={!!busy || !selected || archivedView} onKeyDown={e => {if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {e.preventDefault(); e.currentTarget.form?.requestSubmit();}}}/>
          <div className="composer-actions"><small>Enter để gửi · Shift + Enter xuống dòng</small><button type="submit" className="primary" aria-label="Gửi câu hỏi" title="Gửi câu hỏi" disabled={!selected || !question.trim() || !!busy || !!jobId || archivedView}><ChatIcon kind="send"/></button></div></form>
      </section>
    </main>
  </>;
}
