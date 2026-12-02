import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { api, ApiError } from './api';
import ChatAnswer from './ChatAnswer';
import type { Answer, DocumentSummary, GlobalHistoryItem, KnowledgeEntry, WorkspaceDetail, WorkspaceSynthesis, WorkspaceSource, SourceRef } from './contracts';
import { readQueue, writeQueue, uploadRequestId } from './workspaceUploadQueue';
import type { QueuedPDF } from './workspaceUploadQueue';

const errorText = (error: unknown) => error instanceof Error ? error.message : String(error);
type WorkspaceDocument = {document_id: string; title: string};
type OpenDocument = (id: string, archived?: boolean, history?: GlobalHistoryItem) => void;

function DocumentChoices({documents, chosen, onChange, disabled}: {documents: WorkspaceDocument[]; chosen: string[]; onChange: (ids: string[]) => void; disabled?: boolean}) {
  return <div className="workspace-choices">
    <div className="workspace-choice-heading"><span>{chosen.length}/{documents.length} tài liệu đã chọn</span><button type="button" disabled={disabled || !documents.length} onClick={() => onChange(chosen.length === documents.length ? [] : documents.map(doc => doc.document_id))}>{chosen.length === documents.length ? 'Bỏ chọn tất cả' : 'Chọn tất cả'}</button></div>
    {documents.map(doc => <label className="workspace-choice" key={doc.document_id}><input type="checkbox" disabled={disabled} checked={chosen.includes(doc.document_id)} onChange={event => onChange(event.target.checked ? [...chosen, doc.document_id] : chosen.filter(id => id !== doc.document_id))}/><span>{doc.title}</span></label>)}
  </div>;
}

export function WorkspaceAttach({workspace, userId, documents, refresh, disabled, uploadBlocked, onUploadBusy}: {workspace: WorkspaceDetail; userId: string; documents: DocumentSummary[]; refresh: () => void; disabled: boolean; uploadBlocked: boolean; onUploadBusy: (busy: boolean) => void}) {
  const [expanded, setExpanded] = useState(false);
  const [chosen, setChosen] = useState<string[]>([]);
  const [filter, setFilter] = useState('');
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const [uploading, setUploading] = useState(false);
  const [uploadLabel, setUploadLabel] = useState('');
  const [dragging, setDragging] = useState(false);
  const filePicker = useRef<HTMLInputElement>(null);
  const active = useRef(true);
  const running = useRef(false);
  const [queued, setQueued] = useState<QueuedPDF[]>([]);
  const scope = `${userId}:${workspace.workspace_id}`;
  useEffect(() => {active.current = true; return () => {active.current = false; onUploadBusy(false);};}, []);
  useEffect(() => {
    let cancelled = false;
    void readQueue(scope).then(queue => {
      if (cancelled) return;
      setQueued(queue);
      if (!uploadBlocked && queue.some(item => !item.error)) void upload([]);
    }).catch(error => {if (!cancelled) setError(errorText(error));});
    return () => {cancelled = true;};
  }, [scope, uploadBlocked]);
  const available = documents.filter(doc => !workspace.document_ids.includes(doc.document_id));
  const ids = chosen.filter(id => available.some(doc => doc.document_id === id));
  const visible = available.filter(doc => doc.title.toLocaleLowerCase('vi').includes(filter.toLocaleLowerCase('vi').trim()));
  async function attach() {
    setBusy(true); setNotice(''); setError('');
    const failures: string[] = [];
    const added: string[] = [];
    for (const id of ids) {
      if (!active.current) break;
      try {await api.addWorkspaceDocument(workspace.workspace_id, id); added.push(id);}
      catch (error) {failures.push(`${available.find(doc => doc.document_id === id)?.title}: ${errorText(error)}`);}
    }
    if (!active.current) return;
    setChosen(previous => previous.filter(id => !added.includes(id)));
    if (added.length) {setNotice(`Đã thêm ${added.length} tài liệu.`); refresh();}
    if (failures.length) setError(failures.join('\n'));
    setBusy(false);
  }
  async function upload(files: File[], retry = false, discard = false) {
    if (running.current || uploadBlocked || busy) return;
    running.current = true;
    setUploading(true); onUploadBusy(true); setNotice(''); setError('');
    const failures: string[] = [];
    let added = 0;
    async function processQueue() {
      if (!active.current) return;
      let queue = await readQueue(scope);
      if (discard) queue = queue.filter(item => !item.error);
      if (retry) queue = queue.map(item => item.error ? {...item, id: item.restart ? uploadRequestId() : item.id, accepted: item.restart ? false : item.accepted, error: undefined, restart: false} : item);
      for (const file of files) {
        if (!/\.pdf$/i.test(file.name)) {failures.push(`${file.name}: Chỉ hỗ trợ PDF.`); continue;}
        queue.push({id: uploadRequestId(), file});
      }
      async function persist() {
        await writeQueue(scope, queue);
        if (active.current) setQueued([...queue]);
      }
      await persist();
      const pending = queue.filter(item => !item.error);
      for (const [index, item] of pending.entries()) {
        if (!active.current) return;
        const prefix = `${index + 1}/${pending.length} · ${item.file.name}`;
        try {
          setUploadLabel(`${prefix} · ${item.accepted ? 'Đang khôi phục…' : 'Đang tải lên…'}`);
          const submit = () => api.submit(item.file, progress => {if (active.current) setUploadLabel(`${prefix} · ${progress}% tải lên`);}, item.id);
          let job = item.accepted ? await api.job(item.id).catch(error => {
            if (error instanceof ApiError && error.status === 404) return submit();
            throw error;
          }) : await submit();
          item.accepted = true;
          await persist();
          let retries = 0;
          while (active.current && !['ready', 'partial', 'failed'].includes(job.stage)) {
            setUploadLabel(`${prefix} · Đang xử lý${job.total ? ` (${job.completed || 0}/${job.total})` : '…'}`);
            await new Promise(resolve => setTimeout(resolve, 1000));
            if (!active.current) return;
            try {job = await api.job(job.job_id); retries = 0;}
            catch (error) {
              if (error instanceof ApiError && error.status === 404) {
                job = await submit();
                retries = 0;
              } else if (++retries >= 5) throw error;
            }
          }
          if (!active.current) return;
          if (job.stage === 'failed' || !job.result) {item.restart = true; throw new Error(job.error || 'Không xử lý được PDF.');}
          await api.addWorkspaceDocument(workspace.workspace_id, job.result.document_id);
          queue = queue.filter(entry => entry.id !== item.id);
          await persist();
          added++;
          if (active.current) refresh();
        } catch (error) {
          item.error = errorText(error);
          failures.push(`${item.file.name}: ${item.error}`);
          await persist();
        }
      }
    }
    try {
      if (navigator.locks) await navigator.locks.request(`mldi-upload:${scope}`, processQueue);
      else await processQueue();
      if (active.current) {
        if (added) setNotice(`Đã tải và thêm ${added} PDF vào workspace.`);
        if (failures.length) setError(failures.join('\n'));
        refresh();
      }
    } catch (error) {
      if (active.current) setError(`Không thể khôi phục hàng đợi: ${errorText(error)}`);
    } finally {
      running.current = false;
      if (active.current) {setUploading(false); onUploadBusy(false); setUploadLabel('');}
    }
  }
  return <div className="workspace-add-panel">
    <div className="workspace-choice-heading"><div><strong>Thêm tài liệu từ thư viện</strong><p className="subtle">{available.length} PDF có thể thêm vào workspace.</p></div><button className="accent" type="button" disabled={disabled || !available.length || busy} aria-expanded={expanded} onClick={() => setExpanded(value => !value)}>{expanded ? 'Đóng danh sách' : '+ Chọn tài liệu'}</button></div>
    {expanded && <><input type="search" aria-label="Tìm tài liệu để thêm" placeholder="Tìm tài liệu trong thư viện…" value={filter} onChange={event => setFilter(event.target.value)}/><DocumentChoices documents={visible} chosen={ids.filter(id => visible.some(doc => doc.document_id === id))} disabled={busy} onChange={selection => setChosen([...ids.filter(id => !visible.some(doc => doc.document_id === id)), ...selection])}/><button className="accent" disabled={busy || disabled || !ids.length} onClick={() => void attach()}>{busy ? 'Đang thêm…' : `Thêm ${ids.length} tài liệu`}</button></>}
    <input type="file" ref={filePicker} hidden multiple accept="application/pdf,.pdf" onChange={event => {const files = Array.from(event.target.files || []); event.target.value = ''; void upload(files);}}/>
    <div className={`workspace-dropzone${dragging ? ' is-dragging' : ''}`} onDragOver={event => {event.preventDefault(); if (!uploadBlocked && !uploading) setDragging(true);}} onDragLeave={() => setDragging(false)} onDrop={event => {event.preventDefault(); setDragging(false); void upload(Array.from(event.dataTransfer.files));}}><div><strong>{uploading ? uploadLabel : 'Kéo thả PDF vào đây'}</strong><p className="subtle">{uploading ? 'Tài liệu sẽ tự động được thêm sau khi xử lý.' : 'Hoặc chọn nhiều PDF từ máy tính.'}</p></div><button type="button" disabled={disabled || busy || uploading || uploadBlocked} onClick={() => filePicker.current?.click()}>Tải PDF lên</button></div>
    {!!queued.length && <div className="workspace-choices"><div className="workspace-choice-heading"><strong>Hàng đợi PDF ({queued.length})</strong><span className="subtle">Tự khôi phục khi mở lại trang</span></div>{queued.map(item => <div key={item.id} className="workspace-choice"><span>{item.file.name}</span><small>{item.error || (item.accepted ? 'Đã gửi · chờ xử lý' : 'Chờ tải lên')}</small></div>)}{!uploading && queued.some(item => item.error) && <div className="button-row"><button type="button" disabled={uploadBlocked || disabled} onClick={() => void upload([], true)}>Thử lại</button><button type="button" disabled={uploadBlocked || disabled} onClick={() => void upload([], false, true)}>Bỏ các mục lỗi</button></div>}</div>}
    {notice && <p className="success-message" role="status">{notice}</p>}{error && <p className="error" role="alert">{error}</p>}
  </div>;
}

type QueryResult = {doc: WorkspaceDocument; answer?: Answer; error?: string; createdAt: string};
type QueryRound = {id: number | string; question: string; resolvedQuestion?: string; results: QueryResult[]; synthesis?: WorkspaceSynthesis; error?: string; cancelled?: boolean; pending?: boolean};
const unitLabel = (unit: string) => unit.replace('billion:', 'tỷ ').replace('million:', 'triệu ').replace('thousand:', 'nghìn ').replace(/vnd/g, 'VND').replace(/usd/g, 'USD');
const displayNumber = (value: string) => /^-?\d+(\.\d+)?$/.test(value) ? value.replace(/^-?\d+/, integer => integer.replace(/\B(?=(\d{3})+(?!\d))/g, ' ')).replace('.', ',') : value;
function ComparisonPanel({round, open}: {round: QueryRound; open: OpenDocument}) {
  const synthesis = round.synthesis;
  if (!synthesis || round.results.length < 2) return null;
  function sourceButton(source: WorkspaceSource & {source_refs?: SourceRef[]}) {
    const result = round.results.find(item => item.doc.document_id === source.document_id);
    if (!result?.answer) return null;
    const pages = [...new Set(source.evidence.map(item => item.page))].sort((a, b) => a - b);
    const evidence = source.evidence.map(item => {
      const refs = source.source_refs?.filter(ref => ref.document_id === item.document_id && ref.evidence_id === item.evidence_id && ref.page === item.page && ref.bbox);
      return refs?.length === 1 ? {...item, bbox: refs[0].bbox} : item;
    });
    const answer = {...result.answer, pages, evidence, metadata: {...result.answer.metadata, answer_evidence_ids: evidence.map(item => item.evidence_id)}};
    return <button type="button" key={source.document_id} onClick={() => open(source.document_id, false, {query_id: answer.query_id || `${round.id}:${source.document_id}`, question: round.question, answer, created_at: result.createdAt, document_id: source.document_id, document_title: result.doc.title, focus_evidence: evidence.find(item => !!item.bbox)})}>{result.doc.title} · trang {pages.join(', ')}</button>;
  }
  return <article className="workspace-result workspace-comparison"><h3>Đối chiếu nhiều tài liệu</h3>
    <p className="subtle">{synthesis.supported_document_ids.length}/{round.results.length} tài liệu có nguồn trích dẫn.</p>
    {synthesis.common_statements.length > 0 && <><h4>Nội dung trùng khớp</h4>{synthesis.common_statements.map((statement, index) => <div className="workspace-comparison-row" key={index}><ChatAnswer text={statement.text}/><div className="button-row">{statement.sources.map(sourceButton)}</div></div>)}</>}
    {synthesis.comparisons.length > 0 && <><h4>So sánh chỉ tiêu cùng kỳ và đơn vị</h4>{synthesis.comparisons.map((comparison, index) => <div className="workspace-comparison-row" key={index}>
      <strong>{comparison.metric} · {comparison.period}</strong><p className="subtle">{comparison.numeric_summary ? (comparison.same_value ? 'Giá trị trùng khớp' : 'Giá trị khác nhau') : 'Cần xác nhận định dạng số trong nguồn'}</p>
      <div className="workspace-comparison-table"><table><thead><tr><th>Tài liệu & nguồn</th><th>Giá trị ({unitLabel(comparison.unit)})</th></tr></thead><tbody>{comparison.values.map(value => <tr key={value.document_id}><td>{sourceButton(value)}</td><td><strong>{comparison.numeric_summary ? displayNumber(value.value) : value.value}</strong>{value.original_unit && value.original_unit !== comparison.unit && <small>Gốc: {value.original_value} {unitLabel(value.original_unit)}</small>}{comparison.numeric_summary && !comparison.same_value && <small>{comparison.numeric_summary.maximum_document_ids.includes(value.document_id) ? 'Cao nhất' : comparison.numeric_summary.minimum_document_ids.includes(value.document_id) ? 'Thấp nhất' : ''}</small>}</td></tr>)}</tbody></table></div>
      {comparison.numeric_summary && !comparison.same_value && <p>Chênh lệch cao nhất – thấp nhất: <strong>{displayNumber(comparison.numeric_summary.difference)} {unitLabel(comparison.unit)}</strong></p>}</div>)}</>}
    {!!synthesis.related_statements?.length && <><h4>Đoạn văn liên quan về ngữ nghĩa</h4><p className="subtle">Các đoạn có chủ đề gần nhau; cần đọc nguồn để xác nhận chúng có cùng ý nghĩa hay mâu thuẫn.</p>{synthesis.related_statements.map((pair, index) => <div className="workspace-comparison-row" key={index}>{pair.passages.map(passage => <div key={passage.document_id}><ChatAnswer text={passage.text}/><div className="button-row">{sourceButton(passage)}</div></div>)}</div>)}</>}
    {!synthesis.common_statements.length && !synthesis.comparisons.length && !synthesis.related_statements?.length && <p>Chưa đủ dữ kiện trùng khớp để xác nhận điểm chung hoặc so sánh chỉ tiêu. Xem các kết quả có nguồn riêng bên dưới.</p>}
    {synthesis.missing_document_ids.length > 0 && <p className="subtle">Chưa xác định đủ bằng chứng từ {synthesis.missing_document_ids.map(id => round.results.find(item => item.doc.document_id === id)?.doc.title || id).join(', ')}.</p>}
  </article>;
}
export function WorkspaceChat({workspaceId, userId, documents, open, refresh, topK}: {workspaceId: string; userId: string; documents: WorkspaceDocument[]; open: OpenDocument; refresh: () => void; topK: number}) {
  const selectionKey = `mldi-workspace-chat-selection:${userId}:${workspaceId}`;
  const [chosen, setChosen] = useState<string[] | null>(() => {
    try {
      const value: unknown = JSON.parse(localStorage.getItem(selectionKey) ?? 'null');
      return Array.isArray(value) && value.every(id => typeof id === 'string') ? value : null;
    } catch { return null; }
  });
  const [question, setQuestion] = useState('');
  const [rounds, setRounds] = useState<QueryRound[]>([]);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [historyError, setHistoryError] = useState('');
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState({label: '', completed: 0, total: 0});
  const [elapsed, setElapsed] = useState(0);
  const [saving, setSaving] = useState('');
  const [saved, setSaved] = useState<string[]>([]);
  const [error, setError] = useState('');
  const active = useRef(true);
  const controller = useRef<AbortController | null>(null);
  const nextId = useRef(0);
  useEffect(() => {active.current = true; return () => {active.current = false; controller.current?.abort();};}, []);
  useEffect(() => {
    const request = new AbortController();
    setHistoryLoading(true);
    setHistoryError('');
    api.workspaceQueryHistory(workspaceId, request.signal).then(history => {
      if (request.signal.aborted) return;
      setRounds(history.map(round => ({
        id: round.round_id,
        question: round.question,
        resolvedQuestion: round.resolved_question ?? undefined,
        synthesis: round.synthesis ?? undefined,
        error: round.error ?? undefined,
        cancelled: round.status === 'cancelled' || round.status === 'interrupted',
        pending: round.status === 'running',
        results: round.results.map(result => ({
          doc: {document_id: result.document_id, title: result.document_title},
          answer: result.answer, error: result.error, createdAt: round.created_at,
        })),
      })));
    }).catch(error => {
      if (!request.signal.aborted) setHistoryError(errorText(error));
    }).finally(() => {
      if (!request.signal.aborted) setHistoryLoading(false);
    });
    return () => request.abort();
  }, [workspaceId]);
  useEffect(() => {
    if (!busy) return;
    const started = Date.now();
    const timer = window.setInterval(() => setElapsed(Math.floor((Date.now() - started) / 1000)), 1000);
    return () => window.clearInterval(timer);
  }, [busy]);
  const selected = chosen === null ? documents : documents.filter(doc => chosen.includes(doc.document_id));
  function chooseDocuments(ids: string[]) {
    setChosen(ids);
    try { localStorage.setItem(selectionKey, JSON.stringify(ids)); } catch { /* Storage can be disabled. */ }
  }
  async function ask(event: FormEvent) {
    event.preventDefault();
    const prompt = question.trim();
    if (!prompt || !selected.length || selected.length > 12 || controller.current || historyLoading) return;
    const id = ++nextId.current;
    const request = new AbortController();
    controller.current = request;
    setElapsed(0);
    setProgress({label: 'Đang kết nối backend…', completed: 0, total: selected.length});
    setBusy(true); setQuestion(''); setRounds(previous => [...previous, {id, question: prompt, results: []}]);
    try {
      await api.streamWorkspace(workspaceId, prompt, selected.map(doc => doc.document_id), topK, event => {
        if (!active.current || request.signal.aborted) return;
        if (event.type === 'context') {
          setRounds(previous => previous.map(round => round.id === id ? {...round, resolvedQuestion: event.resolved_question} : round));
        } else if (event.type === 'progress') {
          const title = selected.find(doc => doc.document_id === event.document_id)?.title;
          setProgress({label: event.stage === 'synthesizing' ? 'Đang tổng hợp kết quả…' : `Đang tra cứu: ${title || 'tài liệu'}`, completed: event.completed, total: event.total});
        } else if (event.type === 'result') {
          const doc = selected.find(doc => doc.document_id === event.result.document_id);
          if (!doc) return;
          const result = {doc, answer: event.result.answer, error: event.result.error, createdAt: new Date().toISOString()};
          setRounds(previous => previous.map(round => round.id === id ? {...round, results: [...round.results, result]} : round));
          setProgress(previous => ({...previous, completed: Math.min(previous.total, previous.completed + 1)}));
        } else if (event.type === 'complete') {
          setRounds(previous => previous.map(round => round.id === id ? {...round, synthesis: event.synthesis} : round));
        }
      }, request.signal);
    } catch (error) {
      if (active.current) setRounds(previous => previous.map(round => round.id === id ? {...round, ...(request.signal.aborted ? {cancelled: true} : {error: errorText(error)})} : round));
      if (active.current && error instanceof ApiError && error.status === 422) setQuestion(prompt);
    } finally {
      if (controller.current === request) {
        controller.current = null;
        if (active.current) {setBusy(false); refresh();}
      }
    }
  }
  async function save(round: QueryRound, result: QueryResult, key: string) {
    if (!result.answer) return;
    setSaving(key); setError('');
    try {await api.createKnowledge({title: round.question.slice(0, 100), content: result.answer.answer, document_id: result.doc.document_id, source_query_id: result.answer.query_id}); setSaved(previous => [...previous, key]); refresh();}
    catch (error) {setError(errorText(error));}
    finally {setSaving('');}
  }
  return <section className="app-card workspace-chat-panel"><div><h2>Hỏi đáp tài liệu</h2><p className="subtle">Tra cứu tối đa 12 PDF cùng lúc, đối chiếu dữ kiện và mở nguồn theo từng tài liệu.</p></div>
    <DocumentChoices documents={documents} chosen={selected.map(doc => doc.document_id)} onChange={chooseDocuments} disabled={busy}/>
    {!documents.length && <p className="subtle">Thêm PDF đang hoạt động để bắt đầu hỏi đáp.</p>}
    <div className="workspace-chat-history" aria-live="polite">{rounds.map(round => <div className="workspace-chat-round" key={round.id}><div className="workspace-question">{round.question}</div>{round.resolvedQuestion && <p className="subtle">Tra cứu theo lượt trước: {round.resolvedQuestion}</p>}{round.error && <p className="error" role="alert">{round.error}</p>}<ComparisonPanel round={round} open={open}/>{round.results.map(result => {const key = `${round.id}:${result.doc.document_id}`; const answer = result.answer; return <article className="workspace-result" key={key}><h3>{result.doc.title}</h3>{result.error ? <p className="error">{result.error}</p> : answer && <><ChatAnswer text={answer.answer}/><p className="subtle">{answer.grounding_status === 'unsupported' ? 'Chưa tìm thấy bằng chứng phù hợp.' : `Trang tham chiếu: ${answer.pages.join(', ') || 'Chưa xác định'}`}</p><div className="button-row"><button onClick={() => open(result.doc.document_id, false, {query_id: answer.query_id || key, question: round.question, answer, created_at: result.createdAt, document_id: result.doc.document_id, document_title: result.doc.title})}>Mở tài liệu & nguồn</button><button disabled={!!saving || saved.includes(key)} onClick={() => void save(round, result, key)}>{saved.includes(key) ? 'Đã lưu ghi chú' : saving === key ? 'Đang lưu…' : 'Lưu ghi chú'}</button></div></>}</article>;})}</div>)}</div>
    {historyLoading && <p className="subtle" role="status">Đang mở lịch sử hỏi đáp…</p>}
    {historyError && <p className="error" role="alert">Không tải được lịch sử: {historyError}</p>}
    {rounds.at(-1)?.cancelled && <p className="subtle" role="status">Đã dừng nhận kết quả. Các câu trả lời đã nhận vẫn được giữ lại.</p>}
    {rounds.at(-1)?.pending && <p className="subtle" role="status">Lượt hỏi gần nhất chưa kết thúc.</p>}
    {busy && <div className="workspace-query-progress"><div role="status"><span>{progress.label}</span><small>{progress.completed}/{progress.total} tài liệu · {elapsed}s</small></div><progress aria-label="Tiến độ tra cứu" value={progress.completed} max={Math.max(1, progress.total)}/><button type="button" onClick={() => controller.current?.abort()}>Dừng</button></div>}{error && <p className="error" role="alert">{error}</p>}
    <form className="app-form workspace-chat-form" onSubmit={ask}><label>Nhập câu hỏi<textarea value={question} onChange={event => setQuestion(event.target.value)} placeholder="Bạn muốn tìm hiểu điều gì?" required rows={3} maxLength={4000}/></label>{selected.length > 12 && <p className="error">Chọn tối đa 12 PDF cho mỗi câu hỏi.</p>}<button className="accent" disabled={historyLoading || busy || !selected.length || selected.length > 12 || !question.trim()}>Gửi câu hỏi</button></form>
  </section>;
}

export function WorkspaceNotes({documents, notes, refresh}: {documents: WorkspaceDocument[]; notes: KnowledgeEntry[]; refresh: () => void}) {
  const [editing, setEditing] = useState<KnowledgeEntry | 'new' | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const payload = {title: String(form.get('title')).trim(), content: String(form.get('content')).trim()};
    if (!payload.title || !payload.content) return;
    setBusy(true); setError(''); setNotice('');
    try {
      if (editing === 'new') await api.createKnowledge({...payload, document_id: String(form.get('document'))});
      else if (editing) await api.updateKnowledge(editing.entry_id, payload);
      setEditing(null); setNotice('Đã lưu ghi chú.'); refresh();
    } catch (error) {setError(errorText(error));}
    finally {setBusy(false);}
  }
  return <section className="app-card workspace-note-panel"><div className="workspace-choice-heading"><h2>Ghi chú trong workspace</h2><button className="accent" disabled={busy || !documents.length} onClick={() => setEditing('new')}>+ Tạo ghi chú</button></div>
    {editing && <form className="app-form workspace-note-editor" key={editing === 'new' ? 'new' : editing.entry_id} onSubmit={submit}>
      {editing === 'new' && <label>Tài liệu liên quan<select name="document" required>{documents.map(doc => <option value={doc.document_id} key={doc.document_id}>{doc.title}</option>)}</select></label>}
      <label>Tiêu đề<input name="title" required maxLength={100} defaultValue={editing === 'new' ? '' : editing.title}/></label><label>Nội dung<textarea name="content" required rows={6} defaultValue={editing === 'new' ? '' : editing.content}/></label><div className="button-row"><button className="accent" disabled={busy}>Lưu ghi chú</button><button type="button" disabled={busy} onClick={() => setEditing(null)}>Hủy</button></div></form>}
    {error && <p className="error" role="alert">{error}</p>}{notice && <p className="success-message" role="status">{notice}</p>}
    {notes.map(note => <article className="related-note" key={note.entry_id}><div className="workspace-choice-heading"><h3>{note.title}</h3><button disabled={busy} onClick={() => setEditing(note)}>Chỉnh sửa</button></div><small>{documents.find(doc => doc.document_id === note.document_id)?.title} · {new Date(note.updated_at).toLocaleString('vi-VN')}</small><p>{note.content}</p></article>)}
    {!notes.length && <p className="subtle">Chưa có ghi chú liên quan. Chọn một tài liệu để tạo ghi chú.</p>}
  </section>;
}
