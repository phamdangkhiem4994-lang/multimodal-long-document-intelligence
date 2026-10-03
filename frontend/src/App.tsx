import { useEffect, useState } from 'react';
import { api } from './api';
import type { Answer, DocumentSummary, Evidence, Page } from './contracts';

export default function App() {
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [selected, setSelected] = useState<DocumentSummary | null>(null);
  const [pageNumber, setPageNumber] = useState(1);
  const [page, setPage] = useState<Page | null>(null);
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [highlight, setHighlight] = useState<Evidence | null>(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  function selectDocument(document: DocumentSummary) {
    setSelected(document); setPageNumber(1); setAnswer(null); setHighlight(null); setError('');
  }
  useEffect(() => { api.documents().then(setDocuments).catch(e => setError(String(e.message))); }, []);
  useEffect(() => {
    let active = true;
    setPage(null);
    if (selected) api.page(selected.document_id, pageNumber)
      .then(p => { if (active) setPage(p); }).catch(e => { if (active) setError(e.message); });
    return () => { active = false; };
  }, [selected, pageNumber]);

  async function upload(file?: File) {
    if (!file) return;
    setBusy('Đang phân tích và lập chỉ mục…'); setError(''); setNotice('');
    try {
      const document = await api.upload(file);
      setDocuments(await api.documents()); selectDocument(document);
      setNotice(document.status === 'partial'
        ? `Tài liệu xử lý một phần. Trang cần kiểm tra: ${document.warnings.map(w => w.page).join(', ')}.`
        : 'Tài liệu đã sẵn sàng.');
    } catch (e) { setError((e as Error).message); } finally { setBusy(''); }
  }
  async function ask() {
    if (!selected || !question.trim()) return;
    setBusy('Đang truy xuất bằng chứng…'); setError(''); setHighlight(null);
    try { setAnswer(await api.query(question, selected.document_id)); }
    catch (e) { setError((e as Error).message); } finally { setBusy(''); }
  }
  function locate(evidence: Evidence) {
    const document = documents.find(d => d.document_id === evidence.document_id);
    if (!document) return;
    setSelected(document); setPageNumber(evidence.page); setHighlight(evidence);
  }
  const bbox = highlight?.page === pageNumber && highlight.document_id === selected?.document_id ? highlight.bbox : null;

  return <>
    <header><div><strong>DACN</strong><span>Tài liệu & bằng chứng</span></div><span className="subtle">Không gian làm việc offline</span></header>
    <main>
      <aside className="library">
        <h2>Tài liệu</h2>
        <label className={`upload ${busy ? 'disabled' : ''}`}>+ Tải PDF lên
          <input aria-label="Tải PDF lên" type="file" accept="application/pdf" disabled={!!busy}
            onChange={e => { void upload(e.target.files?.[0]); e.target.value = ''; }}/>
        </label>
        <p className="subtle">Báo cáo, paper, luận văn và tài liệu kỹ thuật.</p>
        {documents.map(d => <button disabled={!!busy} key={d.document_id} className={`document ${selected?.document_id === d.document_id ? 'selected' : ''}`}
          onClick={() => selectDocument(d)}><strong>{d.title}</strong><small>{d.page_count} trang · {d.status === 'partial' ? 'Cần kiểm tra' : 'Sẵn sàng'}</small></button>)}
        {!documents.length && <p className="empty">Tải tài liệu đầu tiên để bắt đầu.</p>}
      </aside>
      <section className="viewer" aria-label="Trang tài liệu">
        <nav><span>{selected?.title || 'Xem tài liệu'}</span>{selected && <a href={api.pdf(selected.document_id)} target="_blank" rel="noreferrer">Mở PDF gốc ↗</a>}</nav>
        {selected ? <>
          <div className="page-controls"><button disabled={pageNumber <= 1 || !!busy} onClick={() => {setPageNumber(n => n - 1); setHighlight(null);}}>←</button>
            <span>Trang {pageNumber} / {selected.page_count}</span><button disabled={pageNumber >= selected.page_count || !!busy} onClick={() => {setPageNumber(n => n + 1); setHighlight(null);}}>→</button></div>
          {page ? <div className="paper"><img alt={`Trang ${pageNumber}`} src={api.image(selected.document_id, pageNumber)}
            onError={() => setError('Không tải được ảnh trang. Kiểm tra PDF gốc còn trên máy.')}/>
            {bbox && <div data-testid="evidence-highlight" className="highlight" style={{left: `${bbox.x0/page.width*100}%`, top: `${bbox.y0/page.height*100}%`, width: `${(bbox.x1-bbox.x0)/page.width*100}%`, height: `${(bbox.y1-bbox.y0)/page.height*100}%`}}/>}
          </div> : <p className="empty">Đang tải trang…</p>}
        </> : <div className="empty viewer-empty"><h1>Đọc tài liệu cùng bằng chứng</h1><p>Chọn PDF bên trái. Khi có câu trả lời, bấm vào bằng chứng để xem vùng nguồn.</p></div>}
      </section>
      <section className="conversation">
        <h2>Hỏi tài liệu</h2><p className="subtle">Câu trả lời hiện trích xuất từ tài liệu và kèm nguồn.</p>
        <form onSubmit={e => {e.preventDefault(); void ask();}}><textarea aria-label="Câu hỏi" placeholder="Bạn muốn tìm điều gì trong tài liệu?" value={question} onChange={e => setQuestion(e.target.value)} disabled={!!busy}/>
          <button className="primary" disabled={!selected || !question.trim() || !!busy}>Tìm câu trả lời</button></form>
        <div role="status" aria-live="polite">{busy || notice}</div>
        {error && <p role="alert" className="error">{error}</p>}
        {answer && <><h3>Câu trả lời</h3><p className="answer">{answer.answer}</p><p className="subtle">{answer.grounding_status === 'unsupported' ? 'Chưa tìm thấy bằng chứng phù hợp.' : 'Có bằng chứng truy xuất; chưa phải kiểm chứng ngữ nghĩa.'}</p>
          <h3>Bằng chứng · {answer.evidence.length}</h3>{answer.evidence.map(e => <button className="evidence" key={`${e.document_id}:${e.evidence_id}`} onClick={() => locate(e)}>
            <small>Trang {e.page} · {e.type}</small><p>{e.caption || e.content || 'Vùng hình ảnh'}</p><span>Xem trên trang ↗</span></button>)}</>}
      </section>
    </main>
  </>;
}
