import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import { api } from './api';
import type { Answer, DocumentSummary, Evidence, HistoryItem, ModelRuntime, SourceRef, UploadJob } from './contracts';
const PDFViewer = lazy(() => import('./PDFViewer'));

function readingState(id: string): {page?: number; question?: string; queryId?: string} {
  try {return JSON.parse(localStorage.getItem(`mldi-reading:${id}`) || '{}');} catch {return {};}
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

export default function App() {
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [selected, setSelected] = useState<DocumentSummary | null>(null);
  const [pageNumber, setPageNumber] = useState(1);
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [highlight, setHighlight] = useState<Evidence | null>(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [libraryError, setLibraryError] = useState('');
  const [notice, setNotice] = useState('');
  const [search, setSearch] = useState('');
  const [archivedView, setArchivedView] = useState(false);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [jobId, setJobId] = useState<string | null>(() => localStorage.getItem('mldi-upload-job'));
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [jobProgress, setJobProgress] = useState<UploadJob | null>(null);
  const [warnings, setWarnings] = useState<number[]>([]);
  const [modelRuntime, setModelRuntime] = useState<ModelRuntime | null>(null);
  const [modelJobId, setModelJobId] = useState<string | null>(null);
  const [modelBusy, setModelBusy] = useState('');
  const [modelNotice, setModelNotice] = useState('');
  const [modelError, setModelError] = useState('');
  const [mobilePanel, setMobilePanel] = useState<'library' | 'viewer' | 'conversation'>('library');
  const initialSelection = useRef(false);
  const queryToken = useRef(0);

  function stopTracking() {
    localStorage.removeItem('mldi-upload-job'); setJobId(null); setJobProgress(null); setBusy('');
    setNotice('Đã đóng theo dõi. Tác vụ trên backend có thể vẫn đang xử lý.');
  }

  function selectDocument(document: DocumentSummary) {
    queryToken.current++;
    const saved = readingState(document.document_id);
    setSelected(document); setPageNumber(Math.max(1, Math.min(document.page_count, saved.page || 1))); setAnswer(null); setHighlight(null); setError('');
    setQuestion(saved.question || ''); setNotice(''); setWarnings([]);
    setMobilePanel('conversation');
  }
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
        const last = d.find(doc => doc.document_id === localStorage.getItem('mldi-selected-document'));
        if(last) selectDocument(last);
      }
    }}).catch(e => {if(active) setLibraryError((e as Error).message);});
    queryToken.current++;
    setSelected(null); setHistory([]); setAnswer(null); setHighlight(null);
    return () => {active = false;};
  }, [archivedView]);
  useEffect(() => {
    let active = true;
    setHistory([]);
    if(selected) api.history(selected.document_id).then(h => {if(active) {
      setHistory(h);
      const saved = readingState(selected.document_id);
      const previous = h.find(item => item.query_id === saved.queryId);
      if(previous) {setAnswer(previous.answer); setQuestion(previous.question);}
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
            localStorage.removeItem('mldi-upload-job'); setJobId(null); setJobProgress(null); setBusy('');
            setError(job.error || 'Không xử lý được tài liệu.'); return;
          }
          if(job.result) {
            const docs = await api.documents();
            if(!active) return;
            localStorage.removeItem('mldi-upload-job'); setJobId(null); setJobProgress(null); setBusy(''); setError('');
            setArchivedView(false); setDocuments(docs); selectDocument(job.result);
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
    const saved = readingState(selected.document_id);
    localStorage.setItem('mldi-selected-document', selected.document_id);
    localStorage.setItem(`mldi-reading:${selected.document_id}`, JSON.stringify({page:pageNumber, question,
      queryId:answer?.query_id || saved.queryId}));
  }, [selected, pageNumber, question, answer]);

  async function upload(file?: File) {
    if (!file) return;
    setBusy('Đang tải PDF lên…'); setUploadProgress(0); setJobProgress(null); setError(''); setNotice('');
    try {
      const job = await api.submit(file, percent => {
        setUploadProgress(percent);
        if (percent === 100) setBusy('Đã truyền xong PDF · đang đợi backend xác nhận…');
      });
      setUploadProgress(null); setBusy('Đã tải PDF lên · đang chờ xử lý…');
      localStorage.setItem('mldi-upload-job', job.job_id); setJobId(job.job_id);
    } catch (e) { setError((e as Error).message); setUploadProgress(null); setBusy(''); }
  }
  async function ask() {
    if (!selected || !question.trim()) return;
    const token = ++queryToken.current;
    const documentId = selected.document_id;
    const prompt = question.trim();
    setBusy('Đang truy xuất bằng chứng…'); setError(''); setHighlight(null); setAnswer(null);
    try {
      const result = await api.query(prompt, documentId);
      if (queryToken.current !== token) return;
      setAnswer(result);
      try {
        const updatedHistory = await api.history(documentId);
        if (queryToken.current === token) setHistory(updatedHistory);
      } catch (e) {
        if (queryToken.current === token) setError(`Đã trả lời nhưng chưa tải được lịch sử: ${(e as Error).message}`);
      }
    } catch (e) {
      if (queryToken.current === token) setError((e as Error).message);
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
      setDocuments(await api.documents(archivedView)); setSelected(null); setAnswer(null); setHistory([]); setHighlight(null);
      setMobilePanel('library');
      setNotice(archivedView ? 'Đã khôi phục tài liệu.' : 'Đã chuyển tài liệu vào lưu trữ. Có thể khôi phục bất kỳ lúc nào.');
    } catch(e) {setError((e as Error).message);} finally {setBusy('');}
  }
  function locate(evidence: Evidence) {
    const document = documents.find(d => d.document_id === evidence.document_id);
    if (!document) return;
    setSelected(document); setPageNumber(evidence.page); setHighlight(evidence);
    setMobilePanel('viewer');
  }
  function locateSource(source: SourceRef) {
    if(!answer) return;
    const evidence = answer.evidence.find(item => item.evidence_id === source.evidence_id && (!source.document_id || item.document_id === source.document_id));
    if(!evidence) return;
    locate({...evidence, page: source.page ?? evidence.page, bbox: source.bbox ?? evidence.bbox ?? null});
  }

  const activeProgress = uploadProgress !== null ? uploadProgress
    : jobId && jobProgress && typeof jobProgress.total === 'number' && jobProgress.total > 0
      && typeof jobProgress.completed === 'number'
      ? Math.max(0, Math.min(100, Math.round(jobProgress.completed * 100 / jobProgress.total))) : null;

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
  const renderEvidence = (e: Evidence) => <button className="evidence" key={`${e.document_id}:${e.evidence_id}`} onClick={() => locate(e)}>
    {visualTypes.has(e.type) && <img className="evidence-thumbnail" src={api.evidenceImage(e.document_id, e.evidence_id)} alt={e.caption || `Bằng chứng trang ${e.page}`} loading="lazy"/>}
    <small>Trang {e.page} · {typeLabels[e.type] || e.type}</small><p>{e.caption || e.content || 'Vùng hình ảnh'}</p><span>Xem trên trang ↗</span>
  </button>;

  return <>
    <header><div><strong>DACN</strong><span>Tài liệu & bằng chứng</span></div><span className="subtle">Không gian làm việc offline</span></header>
    <nav className="mobile-workspace-nav" aria-label="Chuyển khu vực làm việc">
      <button type="button" aria-pressed={mobilePanel === 'library'} onClick={() => setMobilePanel('library')}>Tài liệu</button>
      <button type="button" aria-pressed={mobilePanel === 'viewer'} onClick={() => setMobilePanel('viewer')}>Đọc PDF</button>
      <button type="button" aria-pressed={mobilePanel === 'conversation'} onClick={() => setMobilePanel('conversation')}>Hỏi đáp</button>
    </nav>
    <main className={`workspace workspace-panel-${mobilePanel}`}>
      <aside className="library">
        <h2>Tài liệu</h2>
        {libraryError && <p role="alert" className="error">Không tải được thư viện: {libraryError}</p>}
        <label className={`upload ${busy ? 'disabled' : ''}`}>+ Tải PDF lên
          <input aria-label="Tải PDF lên" type="file" accept="application/pdf" disabled={!!busy || !!jobId || archivedView}
            onChange={e => { void upload(e.target.files?.[0]); e.target.value = ''; }}/>
        </label>
        <p className="subtle">Báo cáo, paper, luận văn và tài liệu kỹ thuật.</p>
        {(uploadProgress !== null || jobId) && <div className="upload-progress-panel" aria-label="Tiến độ tài liệu">
          <strong>{busy || 'Đang kết nối backend…'}</strong>
          {activeProgress !== null && <>
            <div className="upload-progress-track" role="progressbar" aria-label={uploadProgress !== null ? 'Tiến độ tải file' : 'Tiến độ bước xử lý'} aria-valuemin={0} aria-valuemax={100} aria-valuenow={activeProgress}>
              <div className="upload-progress-fill" style={{width: `${activeProgress}%`}} />
            </div>
            <small>{activeProgress}% {uploadProgress !== null ? 'đã truyền' : 'của bước hiện tại'}</small>
          </>}
          {jobId && jobProgress?.elapsed_seconds !== undefined && <small>Thời gian xử lý: {jobProgress.elapsed_seconds} giây</small>}
        </div>}
        {!modelRuntime && modelError && <p role="alert" className="error">Không tải được cấu hình model: {modelError}</p>}
        {modelRuntime && <details className="model-manager">
          <summary>Mô hình · {modelRuntime.active_profile || 'tùy chỉnh'}</summary>
          <p className="subtle">Gợi ý: <strong>{modelRuntime.recommended_profile}</strong> · RAM {modelRuntime.hardware.ram_gb} GB{modelRuntime.hardware.vram_gb ? ` · VRAM ${modelRuntime.hardware.vram_gb} GB` : ''}</p>
          <p className="subtle">Visual: <strong>{modelRuntime.visual_embedding_provider}</strong></p>
          <p className="subtle">VLM: <strong>{modelRuntime.vlm_provider}</strong>{modelRuntime.vlm_model && modelRuntime.vlm_provider !== 'none' ? ` · ${modelRuntime.vlm_model}` : ''}</p>
          {modelRuntime.profiles.map(profile => <div className="model-profile" key={profile.id}>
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
        {documents.filter(d => d.title.toLocaleLowerCase('vi').includes(search.toLocaleLowerCase('vi'))).map(d => <button disabled={!!busy} key={d.document_id} className={`document ${selected?.document_id === d.document_id ? 'selected' : ''}`}
          onClick={() => selectDocument(d)}><strong>{d.title}</strong><small>{d.page_count} trang · {d.status === 'partial' ? 'Cần kiểm tra' : 'Sẵn sàng'}</small></button>)}
        {!documents.length && <p className="empty">{archivedView ? 'Chưa có tài liệu lưu trữ.' : 'Tải tài liệu đầu tiên để bắt đầu.'}</p>}
        {documents.length > 0 && !documents.some(d => d.title.toLocaleLowerCase('vi').includes(search.toLocaleLowerCase('vi'))) && <p className="empty">Không có tài liệu khớp tên.</p>}
        {selected && <button className="archive-action" disabled={!!busy || !!jobId} onClick={() => void moveDocument()}>{archivedView ? 'Khôi phục tài liệu' : 'Chuyển vào lưu trữ'}</button>}
      </aside>
      <section className="viewer" aria-label="Trang tài liệu">
        <nav><span>{selected?.title || 'Xem tài liệu'}</span>{selected && <a href={api.pdf(selected.document_id)} target="_blank" rel="noreferrer">Mở PDF gốc ↗</a>}</nav>
        {answer && <button type="button" className="mobile-return-answer" onClick={() => setMobilePanel('conversation')}>← Quay lại câu trả lời</button>}
        {selected ? <>
          <Suspense fallback={<p className="subtle">Đang mở trình đọc PDF…</p>}><PDFViewer document={selected} pageNumber={pageNumber} highlight={highlight} onPage={n => {setPageNumber(n); setHighlight(null);}}/></Suspense>
        </> : <div className="empty viewer-empty"><h1>Đọc tài liệu cùng bằng chứng</h1><p>Chọn PDF bên trái. Khi có câu trả lời, bấm vào bằng chứng để xem vùng nguồn.</p></div>}
      </section>
      <section className="conversation">
        <h2>Hỏi tài liệu</h2><p className="subtle">Câu trả lời hiện trích xuất từ tài liệu và kèm nguồn.</p>
        <form onSubmit={e => {e.preventDefault(); void ask();}}><textarea aria-label="Câu hỏi" placeholder="Bạn muốn tìm điều gì trong tài liệu?" value={question} onChange={e => setQuestion(e.target.value)} disabled={!!busy}/>
          <button className="primary" disabled={!selected || !question.trim() || !!busy || !!jobId || archivedView}>Tìm câu trả lời</button></form>
        <div role="status" aria-live="polite">{busy || notice}</div>
        {jobId && <button onClick={stopTracking}>Đóng theo dõi tác vụ</button>}
        {warnings.length > 0 && <div className="warning-pages">Trang cần kiểm tra: {warnings.map(n => <button key={n} onClick={() => {setPageNumber(n); setHighlight(null); setMobilePanel('viewer');}}>{n}</button>)}</div>}
        {error && <p role="alert" className="error">{error}</p>}
        {answer && <><h3>Câu trả lời</h3><p className="answer">{answer.answer}</p><p className="subtle">{answer.grounding_status === 'unsupported' ? 'Chưa tìm thấy bằng chứng phù hợp.' : answer.metadata?.synthesis?.status === 'supported' ? 'Đã kiểm tra bằng chứng và phép tính có cấu trúc.' : 'Có bằng chứng truy xuất; chưa phải kiểm chứng ngữ nghĩa.'}</p>
          {answer.metadata?.synthesis && <section className="synthesis" aria-label="Dẫn chứng cho câu trả lời">
            <div className="synthesis-heading"><h3>Kiểm chứng · {answer.metadata.synthesis.claims.length} ý</h3><small>{answer.metadata.synthesis.status === 'supported' ? 'Đủ bằng chứng' : 'Chưa đủ bằng chứng'}</small></div>
            {answer.metadata.synthesis.claims.map(claim => {
              const synthesis = answer.metadata!.synthesis!;
              const calculations = synthesis.calculations.filter(calc => claim.calculation_ids.includes(calc.calculation_id));
              const factIds = new Set(calculations.flatMap(calc => calc.operand_fact_ids));
              const facts = synthesis.facts.filter(fact => factIds.has(fact.fact_id));
              const sources = facts.length ? facts.flatMap(fact => fact.source_refs) : claim.source_refs;
              return <article className="synthesis-claim" key={claim.claim_id}>
                <div className="claim-title"><strong>{claim.text || 'Yêu cầu chưa được chứng minh'}</strong><small>{claim.status === 'supported' ? 'Đã chứng minh' : claim.reason || 'Thiếu bằng chứng'}</small></div>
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
                  return <button key={`${source.evidence_id}:${source.row_index ?? 'e'}:${source.column_index ?? 'e'}:${index}`} disabled={!exists} onClick={() => locateSource(source)}>
                    Trang {source.page ?? '–'}{source.header ? ` · ${source.header}` : ''}{source.raw_value ? ` · ${source.raw_value}` : ''}
                  </button>;
                })}</div>}
              </article>;
            })}
          </section>}
          {citedEvidence.length > 0 && <section aria-label="Bằng chứng được trích dẫn">
            <h3>Bằng chứng được dùng · {citedEvidence.length}</h3>
            {citedEvidence.map(renderEvidence)}
          </section>}
          {additionalEvidence.length > 0 && <details className="retrieval-extra">
            <summary>Ngữ cảnh truy xuất thêm · {additionalEvidence.length}</summary>
            <p className="subtle">Các đoạn này được tìm thấy khi truy xuất nhưng chưa được xác nhận là nguồn cho câu trả lời.</p>
            {additionalEvidence.map(renderEvidence)}
          </details>}</>}
        {highlight && <section className="evidence-detail"><h3>{typeLabels[highlight.type] || highlight.type} · trang {highlight.page}</h3>
          {highlight.caption && <strong>{highlight.caption}</strong>}<p>{highlight.content || 'Bằng chứng hình ảnh: xem vùng được tô trên PDF.'}</p>
          <button onClick={() => setHighlight(null)}>Đóng chi tiết</button></section>}
        {selected && <section className="history"><h3>Lịch sử hỏi đáp · {history.length}</h3>{history.length === 0 && <p className="subtle">Chưa có câu hỏi cho tài liệu này.</p>}
          {history.map(h => <button disabled={!!busy} key={h.query_id} onClick={() => {setQuestion(h.question); setAnswer(h.answer); setHighlight(null);}}><strong>{h.question}</strong><small>{new Date(h.created_at).toLocaleString('vi-VN')}</small></button>)}</section>}
      </section>
    </main>
  </>;
}
