import { useEffect, useRef, useState } from 'react';
import type { FormEvent, ReactNode } from 'react';
import { api } from './api';
import { DocumentWorkspace } from './App';
import { WorkspaceAttach, WorkspaceChat, WorkspaceNotes } from './WorkspaceTools';
import type {
  AppSettings, AuthStatus, DashboardData, DocumentSummary, GlobalHistoryItem,
  KnowledgeEntry, UploadJob, UserProfile, WorkspaceDetail, WorkspaceSummary,
} from './contracts';

type Screen = 'home' | 'reader' | 'workspaces' | 'library' | 'knowledge' | 'history' | 'settings' | 'profile';
type NoteDraft = {title: string; content: string; document_id?: string | null; source_query_id?: string | null};
type OpenDocument = (id: string, archived?: boolean, history?: GlobalHistoryItem) => void;
const navigation: {id: Screen; label: string}[] = [
  {id: 'home', label: 'Trang chủ'}, {id: 'reader', label: 'Đọc & hỏi đáp'},
  {id: 'workspaces', label: 'Workspace'}, {id: 'library', label: 'Thư viện tài liệu'},
  {id: 'knowledge', label: 'Sổ tay kiến thức'}, {id: 'history', label: 'Lịch sử hỏi đáp'},
  {id: 'settings', label: 'Cài đặt'}, {id: 'profile', label: 'Hồ sơ'},
];
const defaultSettings: AppSettings = {language: 'vi', theme: 'light', default_top_k: 5, auto_save_notes: true, reader_zoom: 100, restore_reading_page: true, note_sort: 'recent'};
const message = (error: unknown) => error instanceof Error ? error.message : String(error);
const dateLabel = (date: string) => new Date(date).toLocaleString('vi-VN');
const field = (data: FormData, name: string) => String(data.get(name) || '');
const searchKey = (value: string) => value.toLocaleLowerCase('vi').normalize('NFD').replace(/\p{M}/gu, '').replace(/đ/g, 'd').trim();

type IconName = Screen | 'logout' | 'menu' | 'file' | 'plus' | 'search' | 'grid' | 'list' | 'upload';
function NavIcon({name}: {name: IconName}) {
  const paths: Record<IconName, ReactNode> = {
    home: <><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></>,
    reader: <><path d="M12 6C9 3 5 4 3 5v15c3-2 6-2 9 0 3-2 6-2 9 0V5c-2-1-6-2-9 1Z"/><path d="M12 6v14"/></>,
    workspaces: <path d="M3 6h6l2 2h10v12H3z"/>,
    library: <><rect x="4" y="4" width="4" height="16" rx="1"/><rect x="10" y="4" width="4" height="16" rx="1"/><path d="m16 5 3-1 4 15-4 1z"/></>,
    knowledge: <><rect x="5" y="3" width="15" height="18" rx="2"/><path d="M3 7h4M3 12h4M3 17h4M10 8h6M10 12h6"/></>,
    history: <><path d="M3 12a9 9 0 1 1 3 6.7M3 5v7h7"/><path d="M12 7v5l4 2"/></>,
    settings: <><path d="M4 7h16M4 17h16"/><circle cx="9" cy="7" r="3" fill="var(--app-surface)"/><circle cx="15" cy="17" r="3" fill="var(--app-surface)"/></>,
    profile: <><circle cx="12" cy="8" r="4"/><path d="M4 21v-2a8 8 0 0 1 16 0v2"/></>,
    logout: <><path d="M10 4H4v16h6M10 12h11m-4-4 4 4-4 4"/></>,
    menu: <><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M9 4v16"/></>,
    file: <><path d="M5 3h9l5 5v13H5zM14 3v6h5M8 13h8M8 17h6"/></>,
    plus: <path d="M12 5v14M5 12h14"/>,
    search: <><circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5"/></>,
    grid: <><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></>,
    list: <path d="M8 5h13M8 12h13M8 19h13M3 5h1M3 12h1M3 19h1"/>,
    upload: <path d="M12 16V3m-5 5 5-5 5 5M4 14v7h16v-7"/>,
  };
  return <svg aria-hidden="true" width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">{paths[name]}</svg>;
}

function useData<T>(load: () => Promise<T>, revision: number, key = '') {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    let current = true;
    setLoading(true);
    setError('');
    load().then(value => {if (current) setData(value);})
      .catch(error => {if (current) setError(message(error));})
      .finally(() => {if (current) setLoading(false);});
    return () => {current = false;};
  }, [revision, key]);
  return {data, error, loading};
}

function useAction(onChanged?: () => void) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  async function run(action: () => Promise<unknown>, success = '') {
    setBusy(true); setError(''); setNotice('');
    try {
      await action();
      setNotice(success);
      onChanged?.();
    } catch (error) {setError(message(error));}
    finally {setBusy(false);}
  }
  return {busy, error, notice, run, clearFeedback: () => {setError(''); setNotice('');}};
}

function Feedback({error, notice, loading}: {error?: string; notice?: string; loading?: boolean}) {
  return <>{loading && <p className="subtle" role="status">Đang tải…</p>}
    {error && <p className="error" role="alert">{error}</p>}
    {notice && <p className="success-message" role="status">{notice}</p>}</>;
}

function Page({title, description, action, children}: {title: string; description?: string; action?: ReactNode; children: ReactNode}) {
  return <section className="app-page">
    <div className="page-heading"><div><h1>{title}</h1>{description && <p>{description}</p>}</div>{action}</div>
    {children}
  </section>;
}

function AuthForm({status, onLogin, notice}: {status: AuthStatus; onLogin: (user: UserProfile) => void; notice?: string}) {
  const action = useAction();
  const [register, setRegister] = useState(!status.has_account);
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    await action.run(async () => {
      const credentials = {email: field(data, 'email'), password: field(data, 'password')};
      if (register && credentials.password !== field(data, 'password_confirmation')) {
        throw new Error('Mật khẩu xác nhận chưa khớp.');
      }
      const result = register
        ? await api.register({...credentials, display_name: field(data, 'name')})
        : await api.login(credentials);
      onLogin(result.user);
    });
  }
  async function enterGuestMode() {
    await action.run(async () => onLogin((await api.enterGuestMode()).user));
  }
  return <div className="auth-page"><section className="auth-intro" aria-label="Giới thiệu PDFsmarter">
    <div className="auth-brand"><span className="brand-mark"><NavIcon name="reader"/></span><strong>PDFsmarter</strong></div>
    <div><h1>Đọc sâu hơn.<br/>Tra cứu dễ hơn.</h1><p>Không gian làm việc với tài liệu PDF, câu hỏi và kiến thức của bạn.</p></div>
    <div className="auth-features"><div><NavIcon name="reader"/><span><strong>Đọc và hỏi đáp PDF</strong><small>Tra cứu nội dung, mở bằng chứng ngay trên trang.</small></span></div><div><NavIcon name="workspaces"/><span><strong>Workspace</strong><small>Sắp xếp tài liệu theo từng dự án.</small></span></div><div><NavIcon name="knowledge"/><span><strong>Sổ tay kiến thức</strong><small>Lưu nội dung quan trọng để xem lại.</small></span></div></div>
  </section><section className="auth-card">
    <div className="auth-brand auth-mobile-brand"><span className="brand-mark"><NavIcon name="reader"/></span><strong>PDFsmarter</strong></div>
    <h2>{register ? 'Đăng ký tài khoản' : 'Đăng nhập'}</h2>
    <button type="button" className="primary guest-entry" disabled={action.busy} onClick={() => void enterGuestMode()}>Dùng với tư cách khách</button>
    <p className="subtle">Dữ liệu khách gắn với phiên trên trình duyệt này.</p>
    <Feedback notice={notice}/>
    <Feedback error={action.error}/>
    <form className="app-form" onSubmit={submit}>
      {register && <label>Tên hiển thị<input name="name" required minLength={2} maxLength={80} autoComplete="name"/></label>}
      <label>Email<input name="email" type="email" required autoComplete="email"/></label>
      <label>Mật khẩu<input name="password" type="password" required minLength={register ? 8 : 1} autoComplete={register ? 'new-password' : 'current-password'}/></label>
      {register && <label>Xác nhận mật khẩu<input name="password_confirmation" type="password" required minLength={8} autoComplete="new-password"/></label>}
      <button disabled={action.busy}>{action.busy ? 'Đang xử lý…' : register ? 'Đăng ký' : 'Đăng nhập'}</button>
    </form>
    <button type="button" className="text-button" disabled={action.busy} onClick={() => {action.clearFeedback(); setRegister(value => !value);}}>{register ? 'Đã có tài khoản? Đăng nhập' : 'Chưa có tài khoản? Đăng ký'}</button>
  </section></div>;
}

function HistoryRow({item, onOpen}: {item: GlobalHistoryItem; onOpen: () => void}) {
  const grounded = item.answer.grounding_status === 'grounded';
  return <article className="history-card"><div className="history-card-top"><span className="home-metric-icon"><NavIcon name="history"/></span><div className="row-body"><strong>{item.question}</strong><small>{dateLabel(item.created_at)}</small></div><span className={`document-status${grounded ? '' : ' needs-review'}`}>{grounded ? 'Có bằng chứng' : 'Cần kiểm tra'}</span></div>
    <p className="history-preview">{item.answer.answer}</p><div className="history-card-source"><NavIcon name="file"/><span>{item.document_title}</span></div>
    <div className="history-card-footer"><small>Trang nguồn: {item.answer.pages.join(', ') || 'Chưa xác định'}</small><button onClick={onOpen}>Mở câu trả lời ↗</button></div></article>;
}

function HomeSection({title, action, onAction, children}: {title: string; action: string; onAction: () => void; children: ReactNode}) {
  return <section className="home-section">
    <div className="home-section-heading"><h2>{title}</h2><button className="text-button" onClick={onAction}>{action} <span aria-hidden="true">↗</span></button></div>
    {children}
  </section>;
}

function Home({user, revision, refresh, navigate, open, openHistory, openWorkspace, openNote, onSearch, onUpload}: {user: UserProfile; revision: number; refresh: () => void; navigate: (screen: Screen) => void; open: OpenDocument; openHistory: (item: GlobalHistoryItem) => void; openWorkspace: (id: string) => void; openNote: (id: string) => void; onSearch: () => void; onUpload: () => void}) {
  const {data, error, loading} = useData<DashboardData>(api.dashboard, revision);
  const metrics = data && [
    {label: 'Tài liệu', value: data.metrics.documents, target: 'library'},
    {label: 'Workspace', value: data.metrics.workspace_count, target: 'workspaces'},
    {label: 'Lượt hỏi đáp', value: data.metrics.query_count, target: 'history'},
    {label: 'Ghi chú', value: data.metrics.knowledge_count, target: 'knowledge'},
  ] as {label: string; value: number; target: Screen}[];
  return <section className="app-page home-page">
    <header className="home-heading">
      <div><p className="home-date">{new Date().toLocaleDateString('vi-VN', {weekday: 'long', day: 'numeric', month: 'long', year: 'numeric'})}</p><h1>Xin chào, {user.display_name}</h1><p className="home-description">Đọc tài liệu, tra cứu bằng chứng và quản lý kiến thức của bạn.</p></div>
      <span className="home-brand-illustration" aria-hidden="true"><NavIcon name="reader"/></span>
    </header>
    <button className="global-search-trigger home-search" onClick={onSearch}><NavIcon name="search"/><span>Tìm tài liệu, workspace, ghi chú và câu hỏi…</span><kbd>Ctrl + K</kbd></button>
    <div className="quick-actions">
      <button className="quick-action accent" onClick={onUpload}><NavIcon name="upload"/><span><strong>Tải PDF lên</strong><small>Thêm tài liệu mới</small></span></button>
      <button className="quick-action" onClick={() => navigate('reader')}><NavIcon name="reader"/><span><strong>Hỏi đáp tài liệu</strong><small>Đọc và tra cứu</small></span></button>
      <button className="quick-action" onClick={() => navigate('library')}><NavIcon name="library"/><span><strong>Thư viện tài liệu</strong><small>Quản lý PDF</small></span></button>
      <button className="quick-action" onClick={() => navigate('history')}><NavIcon name="history"/><span><strong>Lịch sử hỏi đáp</strong><small>Xem lại câu trả lời</small></span></button>
    </div>
    {loading && <div className="home-feedback" role="status">Đang tải trang chủ…</div>}
    {error && <div className="home-feedback"><Feedback error={error}/><button onClick={refresh}>Thử lại</button></div>}
    {!loading && !error && data && <>
      <div className="home-metrics" aria-label="Thống kê tài liệu">{metrics?.map(metric => <button className="home-metric" key={metric.target} onClick={() => navigate(metric.target)}><span className="home-metric-icon"><NavIcon name={metric.target}/></span><span className="home-metric-value"><strong>{metric.value.toLocaleString('vi-VN')}</strong><span>{metric.label}</span></span><span className="home-arrow" aria-hidden="true">›</span></button>)}</div>
      <div className="home-layout">
        <div className="home-main-column">
          <HomeSection title="Tài liệu gần đây" action="Thư viện" onAction={() => navigate('library')}>
            {data.recent_documents.length ? <div className="home-document-list">
              <div className="home-document-labels" aria-hidden="true"><span>Tên tài liệu</span><span>Số trang</span><span>Trạng thái</span><span/></div>
              {data.recent_documents.map(doc => <button className="home-document" key={doc.document_id} onClick={() => open(doc.document_id)}>
                <span className="home-document-name"><span className="home-pdf-icon"><NavIcon name="file"/><small>PDF</small></span><strong>{doc.title}</strong></span>
                <span className="home-page-count">{doc.page_count} trang</span><span className={`document-status${doc.status === 'partial' ? ' needs-review' : ''}`}>{doc.status === 'partial' ? 'Cần kiểm tra' : 'Sẵn sàng'}</span><span className="home-arrow" aria-hidden="true">›</span>
              </button>)}
            </div> : <div className="home-empty"><NavIcon name="file"/><div><strong>Chưa có tài liệu</strong><p>Mở trình đọc để tải PDF đầu tiên.</p></div><button onClick={() => navigate('reader')}>Mở trình đọc</button></div>}
          </HomeSection>
          <HomeSection title="Hỏi đáp gần đây" action="Lịch sử" onAction={() => navigate('history')}>
            {data.recent_history.map(item => <button className="home-list-row home-history-row" key={item.query_id} onClick={() => openHistory(item)}><span className="home-row-icon"><NavIcon name="history"/></span><span className="home-row-content"><strong>{item.question}</strong><small>{item.document_title} · {dateLabel(item.created_at)}</small><span className="home-preview">{item.answer.answer}</span></span><span className="home-arrow" aria-hidden="true">›</span></button>)}
            {!data.recent_history.length && <div className="home-empty"><NavIcon name="history"/><div><strong>Chưa có câu hỏi</strong><p>Tra cứu nội dung trong tài liệu để bắt đầu.</p></div><button onClick={() => navigate('reader')}>Hỏi tài liệu</button></div>}
          </HomeSection>
        </div>
        <div className="home-side-column">
          <section className="home-guide"><h2>Bắt đầu với PDFsmarter</h2><ol><li>Tải tài liệu PDF và chờ xử lý.</li><li>Mở tài liệu, tìm kiếm hoặc đặt câu hỏi.</li><li>Kiểm tra bằng chứng và lưu ghi chú.</li></ol></section>
          <HomeSection title="Workspace" action="Quản lý" onAction={() => navigate('workspaces')}>
            {data.recent_workspaces.map(workspace => <button className="home-list-row" key={workspace.workspace_id} onClick={() => openWorkspace(workspace.workspace_id)}><span className="home-row-icon"><NavIcon name="workspaces"/></span><span className="home-row-content"><strong>{workspace.name}</strong><small>{workspace.document_count} tài liệu</small></span><span className="home-arrow" aria-hidden="true">›</span></button>)}
            {!data.recent_workspaces.length && <div className="home-empty"><NavIcon name="workspaces"/><div><strong>Chưa có workspace</strong><p>Nhóm PDF theo môn học hoặc dự án.</p></div><button onClick={() => navigate('workspaces')}>Quản lý</button></div>}
          </HomeSection>
          <HomeSection title="Sổ tay kiến thức" action="Mở sổ tay" onAction={() => navigate('knowledge')}>
            {data.recent_knowledge.map(note => <button className="home-list-row" key={note.entry_id} onClick={() => openNote(note.entry_id)}><span className="home-row-icon"><NavIcon name="knowledge"/></span><span className="home-row-content"><strong>{note.title}</strong><span className="home-preview">{note.content}</span><small>{dateLabel(note.updated_at)}</small></span><span className="home-arrow" aria-hidden="true">›</span></button>)}
            {!data.recent_knowledge.length && <div className="home-empty"><NavIcon name="knowledge"/><div><strong>Chưa có ghi chú</strong><p>Lưu lại nội dung quan trọng từ tài liệu.</p></div><button onClick={() => navigate('knowledge')}>Mở sổ tay</button></div>}
          </HomeSection>
        </div>
      </div>
    </>}
  </section>;
}

function Library({userId, revision, refresh, open, onUpload}: {userId: string; revision: number; refresh: () => void; open: OpenDocument; onUpload: () => void}) {
  const [archived, setArchived] = useState(false);
  const [search, setSearch] = useState('');
  const [sort, setSort] = useState('default');
  const [status, setStatus] = useState('all');
  const [view, setView] = useState<'grid' | 'list'>('grid');
  const {data, error, loading} = useData(() => api.documents(archived), revision, String(archived));
  const action = useAction(refresh);
  const reindexKey = `mldi-reindex-job:${userId}`;
  const [jobId, setJobId] = useState(() => sessionStorage.getItem(reindexKey));
  const [reindexStatus, setReindexStatus] = useState('');
  const [reindexWarning, setReindexWarning] = useState('');
  const refreshRef = useRef(refresh);
  useEffect(() => {refreshRef.current = refresh;}, [refresh]);
  useEffect(() => {
    if (!jobId) return;
    let cancelled = false;
    let timer: number | undefined;
    async function poll(id: string) {
      try {
        const job: UploadJob = await api.job(id);
        if (cancelled) return;
        if (job.stage === 'ready' || job.stage === 'partial' || job.stage === 'failed') {
          sessionStorage.removeItem(reindexKey);
          setJobId(null);
          setReindexStatus(job.stage === 'failed' ? '' : 'Đã cập nhật chỉ mục PDF.');
          setReindexWarning(job.stage === 'failed'
            ? job.error || 'Cập nhật chỉ mục thất bại. Hãy thử lại.'
            : job.stage === 'partial' || job.result?.warnings?.length
              ? 'Chỉ mục đã lưu, một phần dữ liệu PDF cần kiểm tra.' : '');
          refreshRef.current();
          return;
        }
        const label = job.stage === 'parsing' ? 'Đang đọc lại PDF' : job.stage === 'indexing'
          ? 'Đang lập chỉ mục' : job.stage === 'saving' ? 'Đang lưu chỉ mục' : 'Đang chờ cập nhật';
        setReindexStatus(`${label} · ${job.filename}${job.total ? ` (${job.completed ?? 0}/${job.total})` : ''}`);
        timer = window.setTimeout(() => void poll(id), 800);
      } catch (error) {
        if (cancelled) return;
        sessionStorage.removeItem(reindexKey);
        setJobId(null);
        setReindexStatus('');
        setReindexWarning(message(error));
      }
    }
    void poll(jobId);
    return () => {cancelled = true; window.clearTimeout(timer);};
  }, [jobId, reindexKey]);
  function updateIndex(documentId: string) {
    setReindexStatus('');
    setReindexWarning('');
    void action.run(async () => {
      const job = await api.reindex(documentId);
      sessionStorage.setItem(reindexKey, job.job_id);
      setJobId(job.job_id);
    });
  }
  const documents = (data || []).filter(doc => searchKey(doc.title).includes(searchKey(search)) && (status === 'all' || (status === 'partial' ? doc.status === 'partial' : doc.status !== 'partial')));
  if (sort === 'name') documents.sort((a, b) => a.title.localeCompare(b.title, 'vi'));
  if (sort === 'pages') documents.sort((a, b) => b.page_count - a.page_count);
  return <Page title="Thư viện tài liệu" description="Tìm kiếm, mở và lưu trữ PDF." action={<button className="accent" onClick={onUpload}>Tải PDF lên</button>}>
    <section className="app-card library-table"><div className="filter-bar">
      <div className="segmented"><button aria-pressed={!archived} onClick={() => setArchived(false)}>Đang sử dụng</button><button aria-pressed={archived} onClick={() => setArchived(true)}>Lưu trữ</button></div>
      <div className="search-field"><input type="search" aria-label="Tìm tài liệu" placeholder="Tìm theo tên PDF…" value={search} onChange={event => setSearch(event.target.value)}/></div>
      <select aria-label="Lọc trạng thái" value={status} onChange={event => setStatus(event.target.value)}><option value="all">Mọi trạng thái</option><option value="ready">Sẵn sàng</option><option value="partial">Cần kiểm tra</option></select>
      <select aria-label="Sắp xếp tài liệu" value={sort} onChange={event => setSort(event.target.value)}><option value="default">Mặc định</option><option value="name">Tên A–Z</option><option value="pages">Nhiều trang nhất</option></select><ViewToggle view={view} onChange={setView}/>
    </div><Feedback error={error || action.error} notice={action.notice} loading={loading}/><Feedback error={reindexWarning} notice={reindexStatus}/>
      {!loading && !error && <><div className="results-caption" role="status">{documents.length} / {data?.length || 0} tài liệu{(search || status !== 'all') && <button className="text-button" onClick={() => {setSearch(''); setStatus('all');}}>Xóa bộ lọc</button>}</div>
        {documents.length > 0 ? <div className={view === 'grid' ? 'document-card-grid' : 'document-card-list'}>{documents.map(doc => <article className="document-tile" key={doc.document_id}><button className="document-tile-main" onClick={() => open(doc.document_id, archived)}><span className="pdf-tile-icon"><NavIcon name="file"/></span><span><strong>{doc.title}</strong><small>{doc.page_count} trang · PDF</small></span></button><div className="document-tile-footer"><span className={`document-status${doc.status === 'partial' ? ' needs-review' : ''}`}>{doc.status === 'partial' ? 'Cần kiểm tra' : 'Sẵn sàng'}</span>{doc.needs_reindex && <span className="subtle">Chỉ mục chưa cập nhật</span>}<button disabled={action.busy || !!jobId} onClick={() => updateIndex(doc.document_id)}>Cập nhật chỉ mục</button><button disabled={action.busy} onClick={() => void action.run(() => archived ? api.restore(doc.document_id) : api.archive(doc.document_id), archived ? 'Đã khôi phục tài liệu.' : 'Đã lưu trữ tài liệu.')}>{archived ? 'Khôi phục' : 'Lưu trữ'}</button></div></article>)}</div> : <div className="empty-state"><NavIcon name="library"/><strong>{search || status !== 'all' ? 'Không tìm thấy tài liệu' : archived ? 'Chưa có tài liệu lưu trữ' : 'Thư viện chưa có tài liệu'}</strong>{!archived && !search && status === 'all' && <button className="accent" onClick={onUpload}>Tải PDF đầu tiên</button>}</div>}
      </>}
    </section>
  </Page>;
}

function ViewToggle({view, onChange}: {view: 'grid' | 'list'; onChange: (view: 'grid' | 'list') => void}) {
  return <div className="segmented view-toggle"><button aria-label="Dạng lưới" title="Dạng lưới" aria-pressed={view === 'grid'} onClick={() => onChange('grid')}><NavIcon name="grid"/></button><button aria-label="Dạng danh sách" title="Dạng danh sách" aria-pressed={view === 'list'} onClick={() => onChange('list')}><NavIcon name="list"/></button></div>;
}

type WorkspaceTab = 'documents' | 'chat' | 'notes' | 'info';

function WorkspacePage({revision, refresh, open, selectedId, setSelectedId, userId, topK, uploadBlocked, uploading, onUploadBusy}: {revision: number; refresh: () => void; open: OpenDocument; selectedId: string; setSelectedId: (id: string) => void; userId: string; topK: number; uploadBlocked: boolean; uploading: boolean; onUploadBusy: (busy: boolean) => void}) {
  const list = useData<WorkspaceSummary[]>(api.workspaces, revision);
  const docs = useData(() => api.documents(), revision);
  const notes = useData(() => api.knowledge(), revision);
  const detail = useData<WorkspaceDetail | null>(() => selectedId ? api.workspace(selectedId) : Promise.resolve(null), revision, selectedId);
  const action = useAction(refresh);
  const [creating, setCreating] = useState(false);
  const [search, setSearch] = useState('');
  const tabKey = `mldi-workspace-tab:${userId}:${selectedId}`;
  const [tab, setTab] = useState<WorkspaceTab>(() => {
    try {
      const saved = localStorage.getItem(tabKey);
      return saved === 'chat' || saved === 'notes' || saved === 'info' ? saved : 'documents';
    } catch { return 'documents'; }
  });
  const [documentSearch, setDocumentSearch] = useState('');
  const [documentStatus, setDocumentStatus] = useState('all');
  const [documentSort, setDocumentSort] = useState('default');
  const [view, setView] = useState<'grid' | 'list'>(() => localStorage.getItem(`mldi-workspace-view:${userId}`) === 'grid' ? 'grid' : 'list');
  useEffect(() => {localStorage.setItem(`mldi-workspace-view:${userId}`, view);}, [userId, view]);
  useEffect(() => {
    if (!list.loading && !list.error && list.data && selectedId && !list.data.some(item => item.workspace_id === selectedId) && detail.error) setSelectedId('');
  }, [list.loading, list.error, list.data, selectedId, detail.error]);
  const selected = detail.data?.workspace_id === selectedId ? detail.data : null;
  const activeDocuments = (docs.data || []).filter(doc => selected?.document_ids.includes(doc.document_id));
  const workspaces = (list.data || []).filter(item => searchKey(`${item.name} ${item.description}`).includes(searchKey(search)));
  const relatedNotes = (notes.data || []).filter(note => note.document_id && selected?.document_ids.includes(note.document_id));
  const workspaceDocuments = (selected?.documents || []).map(doc => ({...doc, active: docs.data?.find(item => item.document_id === doc.document_id)})).filter(doc => searchKey(doc.title).includes(searchKey(documentSearch)) && (documentStatus === 'all' || (!docs.loading && !docs.error && (documentStatus === 'archived' ? !doc.active : !!doc.active && (documentStatus === 'partial' ? doc.active.status === 'partial' : doc.active.status !== 'partial')))));
  if (documentSort === 'name') workspaceDocuments.sort((a, b) => a.title.localeCompare(b.title, 'vi'));
  if (documentSort === 'pages') workspaceDocuments.sort((a, b) => (b.active?.page_count || 0) - (a.active?.page_count || 0));
  function selectWorkspace(id: string) {setSelectedId(id); setCreating(false); setTab('documents'); setDocumentSearch(''); setDocumentStatus('all');}
  function selectTab(next: WorkspaceTab) {
    setTab(next);
    try { localStorage.setItem(tabKey, next); } catch { /* Storage can be disabled. */ }
  }
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const payload = {name: field(data, 'name'), description: field(data, 'description')};
    void action.run(async () => {
      const workspace = creating ? await api.createWorkspace(payload) : await api.updateWorkspace(selectedId, payload);
      if (creating) selectWorkspace(workspace.workspace_id);
    }, creating ? 'Đã tạo workspace.' : 'Đã cập nhật workspace.');
  }
  return <Page title={selected ? selected.name : 'Workspace'} description={selected ? selected.description || 'Quản lý tài liệu trong workspace.' : 'Tổ chức tài liệu và kiến thức theo môn học, dự án hoặc chủ đề.'} action={selected || creating ? <button disabled={uploading} onClick={() => selectWorkspace('')}>← Tất cả workspace</button> : <button className="accent" onClick={() => {setCreating(true); setSelectedId('');}}><NavIcon name="plus"/> Tạo workspace</button>}>
    <Feedback error={list.error || detail.error || docs.error || notes.error || action.error} notice={action.notice} loading={list.loading || (!!selectedId && detail.loading)}/>
    {!selectedId && !creating && <>
      <div className="home-metrics workspace-metrics">{[{label: 'Workspace', value: list.data?.length, icon: 'workspaces'}, {label: 'Tài liệu trong thư viện', value: docs.data?.length, icon: 'file'}, {label: 'Ghi chú trong sổ tay', value: notes.data?.length, icon: 'knowledge'}].map(metric => <div className="home-metric workspace-metric" key={metric.label}><span className="home-metric-icon"><NavIcon name={metric.icon as IconName}/></span><span className="home-metric-value"><strong>{metric.value ?? '–'}</strong><span>{metric.label}</span></span></div>)}</div>
      {!!list.data?.length && <div className="note-toolbar"><input className="page-search" type="search" aria-label="Tìm workspace" placeholder="Tìm workspace…" value={search} onChange={event => setSearch(event.target.value)}/><span className="subtle">{workspaces.length} workspace</span></div>}
      <div className="workspace-card-grid">{workspaces.map(item => <button className="workspace-tile" key={item.workspace_id} onClick={() => selectWorkspace(item.workspace_id)}><span className="workspace-tile-icon"><NavIcon name="workspaces"/></span><strong>{item.name}</strong><span className="workspace-description">{item.description || 'Chưa có mô tả'}</span><small>{item.document_count} tài liệu · {dateLabel(item.updated_at)}</small></button>)}</div>
      {!list.loading && !list.error && !workspaces.length && <div className="workspace-empty"><span className="workspace-tile-icon"><NavIcon name="workspaces"/></span><h2>{search ? 'Không tìm thấy workspace' : 'Chưa có workspace nào'}</h2><p>{search ? 'Thử tìm với từ khóa khác.' : 'Tạo workspace để nhóm tài liệu và quản lý kiến thức theo dự án.'}</p>{!search && <button className="accent" onClick={() => setCreating(true)}><NavIcon name="plus"/> Tạo workspace đầu tiên</button>}</div>}
    </>}
    {selected && !creating && <><div className="workspace-overview"><div><span>Tài liệu</span><strong>{selected.document_ids.length}</strong></div><div><span>Sẵn sàng</span><strong>{activeDocuments.filter(doc => doc.status !== 'partial').length}</strong></div><div><span>Ghi chú</span><strong>{relatedNotes.length}</strong></div><div><span>Cập nhật</span><strong className="workspace-date">{dateLabel(selected.updated_at)}</strong></div></div><div className="workspace-tabs" aria-label="Nội dung workspace"><button aria-pressed={tab === 'documents'} onClick={() => selectTab('documents')}><NavIcon name="file"/> Tài liệu ({selected.document_ids.length})</button><button aria-pressed={tab === 'chat'} onClick={() => selectTab('chat')}><NavIcon name="search"/> Hỏi đáp AI</button><button aria-pressed={tab === 'notes'} onClick={() => selectTab('notes')}><NavIcon name="knowledge"/> Ghi chú ({relatedNotes.length})</button><button aria-pressed={tab === 'info'} onClick={() => selectTab('info')}><NavIcon name="settings"/> Thông tin</button></div></>}
    {(creating || (selected && tab === 'info')) && <section className="app-card workspace-edit">
        <h2>{creating ? 'Tạo workspace' : 'Thông tin workspace'}</h2>
        <form key={creating ? 'new' : `${selected?.workspace_id}:${selected?.updated_at}`} className="app-form" onSubmit={submit}>
          <label>Tên workspace<input name="name" required minLength={2} maxLength={100} defaultValue={creating ? '' : selected?.name}/></label>
          <label>Mô tả<textarea name="description" maxLength={500} defaultValue={creating ? '' : selected?.description}/></label>
          <div className="button-row"><button className="accent" disabled={action.busy}>{creating ? 'Tạo workspace' : 'Lưu thay đổi'}</button>
            {creating && <button type="button" onClick={() => setCreating(false)}>Hủy</button>}
            {selected && !creating && <button className="danger-button" type="button" disabled={action.busy || uploading} onClick={() => {
              if (window.confirm(`Xóa workspace “${selected.name}”? PDF vẫn được giữ trong thư viện.`)) void action.run(async () => {await api.deleteWorkspace(selected.workspace_id); setSelectedId('');}, 'Đã xóa workspace.');
            }}>Xóa workspace</button>}</div>
        </form>
    </section>}
    {selected && !creating && <section hidden={tab !== 'documents'} className="app-card workspace-documents">
          <WorkspaceAttach key={selected.workspace_id} userId={userId} workspace={selected} documents={docs.data || []} refresh={refresh} disabled={action.busy || docs.loading || !!docs.error} uploadBlocked={uploadBlocked} onUploadBusy={onUploadBusy}/>
          <div className="filter-bar"><input type="search" aria-label="Tìm PDF trong workspace" placeholder="Tìm trong workspace…" value={documentSearch} onChange={event => setDocumentSearch(event.target.value)}/><select aria-label="Lọc trạng thái" value={documentStatus} onChange={event => setDocumentStatus(event.target.value)}><option value="all">Mọi trạng thái</option><option value="ready">Sẵn sàng</option><option value="partial">Cần kiểm tra</option><option value="archived">Đã lưu trữ</option></select><select aria-label="Sắp xếp" value={documentSort} onChange={event => setDocumentSort(event.target.value)}><option value="default">Mặc định</option><option value="name">Tên A–Z</option><option value="pages">Số trang</option></select><ViewToggle view={view} onChange={setView}/></div>
          <div className={view === 'grid' ? 'document-card-grid' : 'document-card-list'}>{workspaceDocuments.map(doc => <article className="document-tile" key={doc.document_id}><button className="document-tile-main" disabled={docs.loading || !!docs.error} onClick={() => open(doc.document_id, !doc.active)}><span className="pdf-tile-icon"><NavIcon name="file"/></span><span><strong>{doc.title}</strong><small>{doc.active ? `${doc.active.page_count} trang` : 'PDF'}</small></span></button><div className="document-tile-footer"><span className={`document-status${doc.active?.status === 'partial' ? ' needs-review' : ''}`}>{docs.loading ? 'Đang tải…' : docs.error ? 'Chưa xác định' : !doc.active ? 'Đã lưu trữ' : doc.active.status === 'partial' ? 'Cần kiểm tra' : 'Sẵn sàng'}</span><button disabled={action.busy} onClick={() => void action.run(() => api.removeWorkspaceDocument(selected.workspace_id, doc.document_id), 'Đã gỡ tài liệu khỏi workspace.')}>Gỡ</button></div></article>)}</div>
          {!workspaceDocuments.length && <div className="empty-state"><NavIcon name="file"/><strong>{selected.document_ids.length ? 'Không tìm thấy tài liệu phù hợp' : 'Chưa có tài liệu trong workspace'}</strong></div>}
    </section>}
    {selected && !creating && <div hidden={tab !== 'chat'}>{(docs.data || !docs.loading) && <WorkspaceChat key={selected.workspace_id} workspaceId={selected.workspace_id} userId={userId} documents={activeDocuments} open={open} refresh={refresh} topK={topK}/>}</div>}
    {selected && !creating && tab === 'notes' && <WorkspaceNotes key={selected.workspace_id} documents={selected.documents || []} notes={relatedNotes} refresh={refresh}/>}
  </Page>;
}

function KnowledgePage({revision, refresh, open, initialId, sort}: {revision: number; refresh: () => void; open: (id: string, queryId?: string) => void; initialId: string; sort: AppSettings['note_sort']}) {
  const [search, setSearch] = useState('');
  const [selectedId, setSelectedId] = useState(initialId);
  const [view, setView] = useState<'grid' | 'list'>('grid');
  const [source, setSource] = useState<'all' | 'document' | 'manual'>('all');
  const [order, setOrder] = useState(sort);
  const [editing, setEditing] = useState<KnowledgeEntry | 'new' | null>(null);
  const notes = useData(() => api.knowledge(), revision);
  const action = useAction(refresh);
  const selected = notes.data?.find(note => note.entry_id === selectedId);
  const entries = (notes.data || []).filter(note => (source === 'all' || (source === 'document' ? !!note.document_id : !note.document_id)) && searchKey(`${note.title} ${note.content}`).includes(searchKey(search))).sort((a, b) =>
    order === 'title' ? a.title.localeCompare(b.title, 'vi') : order === 'oldest' ? a.updated_at.localeCompare(b.updated_at) : b.updated_at.localeCompare(a.updated_at));
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const payload = {title: field(data, 'title'), content: field(data, 'content')};
    void action.run(async () => {
      const saved = editing && editing !== 'new' ? await api.updateKnowledge(editing.entry_id, payload) : await api.createKnowledge(payload);
      setSelectedId(saved.entry_id);
      setEditing(null);
    }, 'Đã lưu ghi chú.');
  }
  return <Page title={selected && !editing ? selected.title : 'Sổ tay kiến thức'} description={selected && !editing ? `Cập nhật ${dateLabel(selected.updated_at)}` : 'Lưu ghi chú và câu trả lời có dẫn nguồn.'} action={selectedId || editing ? <button onClick={() => {setSelectedId(''); setEditing(null);}}>← Tất cả ghi chú</button> : <button className="accent" onClick={() => setEditing('new')}><NavIcon name="plus"/> Ghi chú mới</button>}>
    <Feedback error={notes.error || action.error} notice={action.notice} loading={notes.loading}/>
    {editing && <section className="app-card note-editor"><h2>{editing === 'new' ? 'Ghi chú mới' : 'Chỉnh sửa ghi chú'}</h2><form className="app-form" key={editing === 'new' ? 'new' : editing.entry_id} onSubmit={submit}>
      <label>Tiêu đề<input name="title" required maxLength={160} defaultValue={editing === 'new' ? '' : editing.title}/></label>
      <label>Nội dung<textarea name="content" required rows={8} maxLength={30000} defaultValue={editing === 'new' ? '' : editing.content}/></label>
      <div className="button-row"><button className="accent" disabled={action.busy}>Lưu ghi chú</button><button type="button" onClick={() => setEditing(null)}>Hủy</button></div>
    </form></section>}
    {!editing && selected && <article className="app-card knowledge-detail"><div className="knowledge-detail-header"><span className="home-metric-icon"><NavIcon name="knowledge"/></span><span className="note-kind">{selected.document_id ? 'Ghi chú từ tài liệu' : 'Ghi chú cá nhân'}</span><div className="button-row">{selected.document_id && <button onClick={() => open(selected.document_id!, selected.source_query_id ?? undefined)}>{selected.source_query_id ? 'Mở lượt hỏi gốc' : 'Mở tài liệu nguồn'}</button>}<button onClick={() => setEditing(selected)}>Sửa</button><button className="danger-button" disabled={action.busy} onClick={() => {if (window.confirm('Xóa ghi chú này?')) void action.run(async () => {await api.deleteKnowledge(selected.entry_id); setSelectedId('');}, 'Đã xóa ghi chú.');}}>Xóa</button></div></div><div className="knowledge-content">{selected.content}</div></article>}
    {!editing && !selected && !notes.loading && <><div className="filter-bar note-toolbar"><input type="search" className="page-search" aria-label="Tìm ghi chú" placeholder="Tìm trong sổ tay…" value={search} onChange={event => setSearch(event.target.value)}/><select aria-label="Sắp xếp ghi chú" value={order} onChange={event => setOrder(event.target.value as AppSettings['note_sort'])}><option value="recent">Mới nhất</option><option value="oldest">Cũ nhất</option><option value="title">Tên A–Z</option></select><ViewToggle view={view} onChange={setView}/></div>
    <div className="knowledge-layout"><aside className="knowledge-filters" aria-label="Lọc ghi chú">{([{id: 'all', label: 'Tất cả', count: notes.data?.length}, {id: 'document', label: 'Từ tài liệu', count: notes.data?.filter(note => note.document_id).length}, {id: 'manual', label: 'Ghi chú cá nhân', count: notes.data?.filter(note => !note.document_id).length}] as const).map(filter => <button key={filter.id} aria-pressed={source === filter.id} onClick={() => setSource(filter.id)}><NavIcon name={filter.id === 'document' ? 'file' : 'knowledge'}/><span>{filter.label}</span><small>{filter.count ?? 0}</small></button>)}</aside>
    <div><div className={view === 'grid' ? 'note-grid' : 'knowledge-list'}>{entries.map(note => <button key={note.entry_id} className="knowledge-tile" onClick={() => setSelectedId(note.entry_id)}><span className="knowledge-tile-heading"><span className="home-metric-icon"><NavIcon name="knowledge"/></span><span><strong>{note.title}</strong><small className="note-kind">{note.document_id ? 'Từ tài liệu' : 'Cá nhân'}</small></span></span><span className="knowledge-excerpt">{note.content}</span><small className="knowledge-date">Cập nhật {dateLabel(note.updated_at)}</small></button>)}</div>
    {!entries.length && <div className="workspace-empty"><span className="workspace-tile-icon"><NavIcon name="knowledge"/></span><h2>Chưa có ghi chú phù hợp</h2><button className="accent" onClick={() => setEditing('new')}>Tạo ghi chú</button></div>}</div></div></>}
  </Page>;
}

function HistoryPage({revision, openHistory}: {revision: number; openHistory: (item: GlobalHistoryItem) => void}) {
  const [search, setSearch] = useState('');
  const [submittedSearch, setSubmittedSearch] = useState('');
  const [grounding, setGrounding] = useState('all');
  const [order, setOrder] = useState('recent');
  const history = useData(() => api.allHistory(submittedSearch), revision, submittedSearch);
  const entries = (history.data || []).filter(item => grounding === 'all' || (grounding === 'grounded' ? item.answer.grounding_status === 'grounded' : item.answer.grounding_status !== 'grounded')).sort((a,b) => order === 'oldest' ? a.created_at.localeCompare(b.created_at) : b.created_at.localeCompare(a.created_at));
  return <Page title="Lịch sử hỏi đáp" description="Xem lại câu trả lời và quay về trang chứa bằng chứng.">
    <section className="history-page-content">
      <form className="filter-bar" onSubmit={event => {event.preventDefault(); setSubmittedSearch(search);}}>
        <input type="search" aria-label="Tìm lịch sử" placeholder="Tìm câu hỏi hoặc câu trả lời…" value={search} onChange={event => {setSearch(event.target.value); if (!event.target.value) setSubmittedSearch('');}}/><button disabled={history.loading}>Tìm kiếm</button><select aria-label="Lọc theo bằng chứng" value={grounding} onChange={event => setGrounding(event.target.value)}><option value="all">Mọi trạng thái</option><option value="grounded">Có bằng chứng</option><option value="unsupported">Cần kiểm tra</option></select><select aria-label="Sắp xếp lịch sử" value={order} onChange={event => setOrder(event.target.value)}><option value="recent">Mới nhất</option><option value="oldest">Cũ nhất</option></select>{(submittedSearch || grounding !== 'all') && <button type="button" onClick={() => {setSearch(''); setSubmittedSearch(''); setGrounding('all');}}>Xóa bộ lọc</button>}
      </form><Feedback error={history.error} loading={history.loading}/>
      {!history.loading && !history.error && <><div className="results-caption" role="status">{entries.length} / {history.data?.length || 0} câu hỏi{history.data?.length === 250 ? ' · Tối đa 250 kết quả' : ''}</div><div className="history-card-grid">{entries.map(item => <HistoryRow key={item.query_id} item={item} onOpen={() => openHistory(item)}/>)}</div>{!entries.length && <div className="workspace-empty"><span className="workspace-tile-icon"><NavIcon name="history"/></span><h2>Không tìm thấy câu hỏi</h2><p>{submittedSearch || grounding !== 'all' ? 'Thử thay đổi bộ lọc tìm kiếm.' : 'Các câu hỏi đã gửi sẽ xuất hiện tại đây.'}</p></div>}</>}
    </section>
  </Page>;
}

const settingsSections = [
  {id: 'general', label: 'Giao diện', icon: 'settings'},
  {id: 'reader', label: 'Trình đọc PDF', icon: 'reader'},
  {id: 'ai', label: 'AI & truy xuất', icon: 'reader'},
  {id: 'processing', label: 'Xử lý tài liệu', icon: 'file'},
  {id: 'notebook', label: 'Sổ tay kiến thức', icon: 'knowledge'},
  {id: 'data', label: 'Dữ liệu & lịch sử', icon: 'history'},
  {id: 'system', label: 'Thông tin hệ thống', icon: 'settings'},
] as const;

function SettingsPage({settings, onSettings, navigate}: {settings: AppSettings; onSettings: (settings: AppSettings) => void; navigate: (screen: Screen) => void}) {
  const action = useAction();
  const [section, setSection] = useState<(typeof settingsSections)[number]['id']>('general');
  const [draft, setDraft] = useState(settings);
  const [revision, setRevision] = useState(0);
  const metrics = useData(api.dashboard, revision);
  const health = useData(api.health, revision);
  const runtime = useData(api.modelRuntime, revision);
  const processing = useData(api.runtimeStatus, revision);
  const storage = useData(api.storageUsage, revision);
  const sizeLabel = (bytes?: number) => bytes == null ? '—' : bytes >= 1024 * 1024 ? `${(bytes / 1024 / 1024).toLocaleString('vi-VN', {maximumFractionDigits: 1})} MB` : `${(bytes / 1024).toLocaleString('vi-VN', {maximumFractionDigits: 1})} KB`;
  useEffect(() => setDraft(settings), [settings]);
  const dirty = JSON.stringify(draft) !== JSON.stringify(settings);
  function update<K extends keyof AppSettings>(key: K, value: AppSettings[K]) {
    setDraft(current => ({...current, [key]: value})); action.clearFeedback();
  }
  const heading = settingsSections.find(item => item.id === section)?.label;
  const valid = Number.isInteger(draft.default_top_k) && draft.default_top_k >= 1 && draft.default_top_k <= 20;
  return <Page title="Cài đặt hệ thống" description="Cá nhân hóa trải nghiệm đọc và nghiên cứu tài liệu.">
    <div className="settings-layout">
      <nav className="app-card settings-nav" aria-label="Nhóm cài đặt">{settingsSections.map(item => <button type="button" key={item.id} className={section === item.id ? 'selected' : ''} aria-current={section === item.id ? 'page' : undefined} onClick={() => setSection(item.id)}><NavIcon name={item.icon}/>{item.label}</button>)}</nav>
      <section className="app-card settings-content">
        <div className="profile-section-heading"><h2>{heading}</h2></div>
        <form className="app-form" onSubmit={event => {event.preventDefault(); if (dirty && valid) void action.run(async () => {onSettings(await api.saveSettings(draft));}, 'Đã lưu cài đặt.');}}>
          <fieldset disabled={action.busy} className="settings-fields">
            {section === 'general' && <>
              <div className="settings-row"><div><strong>Chế độ giao diện</strong><p>Chọn màu hiển thị của ứng dụng.</p></div><select aria-label="Chế độ giao diện" value={draft.theme} onChange={e => update('theme', e.target.value as AppSettings['theme'])}><option value="light">Sáng</option><option value="dark">Tối</option><option value="system">Theo hệ thống</option></select></div>
              <div className="settings-row"><div><strong>Ngôn ngữ</strong><p>Ngôn ngữ hiển thị của ứng dụng.</p></div><span>Tiếng Việt</span></div>
            </>}
            {section === 'reader' && <>
              <div className="settings-row"><div><strong>Độ phóng mặc định</strong><p>100% tương ứng với vừa chiều rộng trình đọc.</p></div><select aria-label="Độ phóng mặc định" value={draft.reader_zoom} onChange={e => update('reader_zoom', Number(e.target.value))}>{Array.from({length: 9}, (_, i) => 50 + i * 25).map(value => <option key={value} value={value}>{value}%</option>)}</select></div>
              <label className="settings-row"><div><strong>Tiếp tục đọc</strong><p>Mở lại trang PDF đã đọc gần nhất trên trình duyệt này.</p></div><input type="checkbox" role="switch" checked={draft.restore_reading_page} onChange={e => update('restore_reading_page', e.target.checked)}/></label>
            </>}
            {section === 'ai' && <>
              <div className="settings-row"><div><strong>Số kết quả truy xuất (Top-K)</strong><p>Số lượng bằng chứng truy xuất mặc định, từ 1 đến 20.</p></div><input aria-label="Top-K" type="number" min={1} max={20} required value={draft.default_top_k || ''} onChange={e => update('default_top_k', Number(e.target.value))}/></div>
              <div className="settings-row"><div><strong>Profile mô hình đang sử dụng</strong><p>Quản lý tải và chuyển mô hình trong trang đọc tài liệu.</p></div><span>{runtime.loading ? 'Đang tải…' : runtime.data?.active_profile || (runtime.error ? 'Không kết nối' : 'Tùy chỉnh')}</span></div>
              <div className="settings-row"><div><strong>Quản lý mô hình</strong><p>Chuyển profile có thể cần cập nhật lại chỉ mục.</p></div><button type="button" onClick={() => navigate('reader')}>Mở trình đọc</button></div>
            </>}
            {section === 'notebook' && <>
              <label className="settings-row"><div><strong>Tự động lưu câu trả lời</strong><p>Lưu câu trả lời có bằng chứng vào sổ tay.</p></div><input type="checkbox" role="switch" checked={draft.auto_save_notes} onChange={e => update('auto_save_notes', e.target.checked)}/></label>
              <div className="settings-row"><div><strong>Thứ tự ghi chú</strong><p>Áp dụng khi xem danh sách ghi chú.</p></div><select aria-label="Thứ tự ghi chú" value={draft.note_sort} onChange={e => update('note_sort', e.target.value as AppSettings['note_sort'])}><option value="recent">Mới cập nhật</option><option value="oldest">Cũ nhất</option><option value="title">Theo tiêu đề</option></select></div>
            </>}
            {section === 'processing' && <>
              <div className="settings-row"><div><strong>OCR</strong><p>Cấu hình nhận dạng chữ trên backend.</p></div><span>{processing.data?.ocr_provider ?? '—'}</span></div>
              <div className="settings-row"><div><strong>Ngôn ngữ OCR</strong><p>Mã ngôn ngữ nhận dạng đang được cấu hình.</p></div><span>{processing.data?.ocr_language ?? '—'}</span></div>
              <div className="settings-row"><div><strong>Phân tích bố cục</strong><p>Phương pháp phân tích cấu trúc trang và bảng.</p></div><span>{processing.data?.layout_provider ?? '—'}</span></div>
              <Feedback loading={processing.loading} error={processing.error}/>
            </>}
            {section === 'data' && <>
              <Feedback loading={metrics.loading} error={metrics.error}/>
              <div className="settings-row"><div><strong>Dung lượng PDF gốc</strong><p>Tổng dung lượng các PDF đang có trong danh mục.</p></div><span>{sizeLabel(storage.data?.pdf_bytes)}</span></div>
              <div className="settings-row"><div><strong>Chỉ mục và cơ sở dữ liệu</strong><p>File chỉ mục chính / file SQLite.</p></div><span>{sizeLabel(storage.data?.index_bytes)} / {sizeLabel(storage.data?.database_bytes)}</span></div>
              <Feedback loading={storage.loading} error={storage.error}/>
              <div className="settings-row"><div><strong>Tài liệu</strong><p>{metrics.data?.metrics.archived_documents ?? '—'} tài liệu đã lưu trữ</p></div><span>{metrics.data?.metrics.documents ?? '—'} đang hoạt động</span><button type="button" onClick={() => navigate('library')}>Thư viện</button></div>
              <div className="settings-row"><div><strong>Lịch sử hỏi đáp</strong><p>{metrics.data?.metrics.query_count ?? '—'} lượt hỏi đáp đã lưu</p></div><button type="button" onClick={() => navigate('history')}>Xem lịch sử</button></div>
              <div className="settings-row"><div><strong>Sổ tay</strong><p>{metrics.data?.metrics.knowledge_count ?? '—'} ghi chú</p></div><button type="button" onClick={() => navigate('knowledge')}>Mở sổ tay</button></div>
            </>}
            {section === 'system' && <>
              <div className="settings-row"><div><strong>Backend</strong><p>Trạng thái kết nối API.</p></div><span role="status">{health.loading ? 'Đang kiểm tra…' : health.data?.status === 'ok' ? 'Đang hoạt động' : 'Không kết nối'}</span></div>
              <div className="settings-row"><div><strong>Embedding / Reranker</strong><p>Cấu hình đang chạy trên backend.</p></div><span>{runtime.data ? `${runtime.data.embedding_provider} / ${runtime.data.reranker_provider}` : '—'}</span></div>
              <div className="settings-row"><div><strong>AI đa phương thức</strong><p>Nhà cung cấp VLM hiện tại.</p></div><span>{runtime.data?.vlm_provider ?? '—'}</span></div>
              <div className="settings-row"><div><strong>Phiên bản API</strong><p>Phiên bản hợp đồng runtime.</p></div><span>{processing.data?.contract_version ?? '—'}</span></div>
              <Feedback error={runtime.error || health.error}/><button type="button" onClick={() => setRevision(value => value + 1)}>Kiểm tra lại</button>
            </>}
          </fieldset>
          <Feedback error={action.error} notice={action.notice}/>
          <div className="profile-form-footer"><span className="subtle">{dirty ? 'Có thay đổi chưa lưu' : 'Cài đặt đã được lưu'}</span><div className="button-row"><button type="button" disabled={!dirty || action.busy} onClick={() => {setDraft(settings); action.clearFeedback();}}>Hủy thay đổi</button><button className="accent" disabled={!dirty || !valid || action.busy}>{action.busy ? 'Đang lưu…' : 'Lưu cài đặt'}</button></div></div>
        </form>
      </section>
    </div>
  </Page>;
}

function PasswordField({label, name, value, onChange, autoComplete}: {
  label: string; name: string; value: string; onChange: (value: string) => void; autoComplete: string;
}) {
  const [visible, setVisible] = useState(false);
  return <div className="profile-password-field">
    <label htmlFor={name}>{label}</label>
    <div className="profile-password-input">
      <input id={name} name={name} type={visible ? 'text' : 'password'} required value={value} onChange={event => onChange(event.target.value)} autoComplete={autoComplete}/>
      <button type="button" aria-label={visible ? 'Ẩn ' + label.toLowerCase() : 'Hiện ' + label.toLowerCase()} aria-pressed={visible} onClick={() => setVisible(value => !value)}>
        <svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round"><path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/>{visible && <path d="M3 3l18 18"/>}</svg>
      </button>
    </div>
  </div>;
}

function UserAvatar({user, large = false}: {user: UserProfile; large?: boolean}) {
  const initials = user.display_name.trim().split(/\s+/).map(part => part[0]).filter(Boolean).slice(-2).join('').toUpperCase() || '?';
  return <span className={`user-avatar${large ? ' profile-avatar' : ''}`} aria-hidden="true">{user.avatar ? <img src={user.avatar} alt=""/> : initials}</span>;
}

async function prepareAvatar(file: File): Promise<string> {
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type) || file.size > 10 * 1024 * 1024) throw new Error('Chọn ảnh JPG, PNG hoặc WebP tối đa 10 MB.');
  const bitmap = await createImageBitmap(file);
  try {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 256;
    const context = canvas.getContext('2d');
    if (!context) throw new Error('Không thể xử lý ảnh.');
    const side = Math.min(bitmap.width, bitmap.height);
    context.fillStyle = '#ffffff'; context.fillRect(0, 0, 256, 256);
    context.drawImage(bitmap, (bitmap.width - side) / 2, (bitmap.height - side) / 2, side, side, 0, 0, 256, 256);
    return canvas.toDataURL('image/jpeg', 0.85);
  } finally {bitmap.close();}
}

function ProfilePage({user, onProfile, onSignOut, onLogout, signingOut, onSettings, revision}: {
  user: UserProfile; onProfile: (user: UserProfile) => void; onSignOut: (notice?: string) => void;
  onLogout: () => void; signingOut: boolean; onSettings: () => void; revision: number;
}) {
  const profile = useAction();
  const password = useAction();
  const [name, setName] = useState(user.display_name);
  const [email, setEmail] = useState(user.email);
  const [bio, setBio] = useState(user.bio || '');
  const [avatar, setAvatar] = useState(user.avatar || '');
  const avatarAction = useAction();
  const dashboard = useData(api.dashboard, revision);
  const [current, setCurrent] = useState('');
  const [next, setNext] = useState('');
  const [confirm, setConfirm] = useState('');
  const dirty = name.trim() !== user.display_name || email.trim() !== user.email || bio !== (user.bio || '') || avatar !== (user.avatar || '');
  const passwordError = next && next.length < 8 ? 'Mật khẩu mới cần ít nhất 8 ký tự.'
    : next && next === current ? 'Mật khẩu mới phải khác mật khẩu hiện tại.'
    : confirm && confirm !== next ? 'Mật khẩu xác nhận không khớp.' : '';
  const busy = profile.busy || password.busy || avatarAction.busy || signingOut;

  async function saveProfile(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!dirty || busy || name.trim().length < 2) return;
    await profile.run(async () => {
      const updated = await api.updateProfile({email: email.trim(), display_name: name.trim(), bio, avatar});
      onProfile(updated);
      setName(updated.display_name);
      setEmail(updated.email);
      setBio(updated.bio || ''); setAvatar(updated.avatar || '');
    }, 'Đã lưu thông tin cá nhân.');
  }

  async function changePassword(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || !current || !next || next !== confirm || passwordError) return;
    await password.run(async () => {
      await api.updatePassword({current_password: current, new_password: next});
      onSignOut('Đã đổi mật khẩu. Vui lòng đăng nhập bằng mật khẩu mới.');
    });
  }

  return <Page title="Hồ sơ cá nhân" description="Quản lý thông tin cá nhân và bảo mật tài khoản.">
    <div className="profile-layout">
      <aside className="app-card profile-identity">
        <UserAvatar user={{...user, avatar}} large/>
        <h2>{user.display_name}</h2>
        <p className="profile-email">{user.email}</p>
        <span className="profile-status"><span/>Đang đăng nhập</span>
        {user.bio && <p className="profile-bio">{user.bio}</p>}
        <dl className="profile-meta">
          <div><dt>Loại tài khoản</dt><dd>Cục bộ</dd></div>
          <div><dt>Ngày tham gia</dt><dd>{new Date(user.created_at).toLocaleDateString('vi-VN')}</dd></div>
        </dl>
        <button className="profile-settings" onClick={onSettings}><NavIcon name="settings"/>Cài đặt hệ thống<span aria-hidden="true">→</span></button>
        <div className="profile-activity"><h3>Hoạt động</h3><Feedback loading={dashboard.loading} error={dashboard.error}/>{dashboard.data && <dl>{([
          ['Tài liệu', dashboard.data.metrics.documents], ['Workspace', dashboard.data.metrics.workspace_count], ['Lượt hỏi đáp', dashboard.data.metrics.query_count], ['Ghi chú', dashboard.data.metrics.knowledge_count],
        ] as const).map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>}</div>
      </aside>
      <div className="profile-sections">
        <section className="app-card profile-card">
          <div className="profile-section-heading"><h2>Thông tin cá nhân</h2><p>Tên hiển thị và email dùng cho tài khoản của bạn.</p></div>
          <form className="app-form profile-form" onSubmit={saveProfile}>
            <fieldset disabled={busy}>
              <div className="avatar-edit"><UserAvatar user={{...user, avatar}}/><div><label htmlFor="profile-avatar-file">Ảnh đại diện</label><input id="profile-avatar-file" type="file" accept="image/jpeg,image/png,image/webp" onChange={event => {const file = event.target.files?.[0]; event.target.value = ''; if (file) void avatarAction.run(async () => {setAvatar(await prepareAvatar(file)); profile.clearFeedback();}, '');}}/><span className="subtle">JPG, PNG, WebP · Tối đa 10 MB</span></div>{avatar && <button type="button" onClick={() => {setAvatar(''); avatarAction.clearFeedback(); profile.clearFeedback();}}>Xóa ảnh</button>}</div>
              <Feedback error={avatarAction.error}/>
              <label>Tên hiển thị<input name="name" required minLength={2} maxLength={80} autoComplete="name" value={name} onChange={event => {setName(event.target.value); profile.clearFeedback();}}/></label>
              <label>Email<input name="email" type="email" required autoComplete="email" value={email} onChange={event => {setEmail(event.target.value); profile.clearFeedback();}}/></label>
              <label>Giới thiệu<textarea name="bio" maxLength={300} value={bio} placeholder="Viết vài dòng về bạn" onChange={event => {setBio(event.target.value); profile.clearFeedback();}}/><span className="subtle">{bio.length}/300 ký tự</span></label>
            </fieldset>
            <Feedback error={profile.error} notice={profile.notice}/>
            <div className="profile-form-footer"><span className="subtle">{dirty ? 'Có thay đổi chưa lưu' : ''}</span><div className="button-row">
              <button type="button" disabled={!dirty || busy} onClick={() => {setName(user.display_name); setEmail(user.email); setBio(user.bio || ''); setAvatar(user.avatar || ''); profile.clearFeedback(); avatarAction.clearFeedback();}}>Hủy thay đổi</button>
              <button className="accent" disabled={!dirty || busy || name.trim().length < 2 || !email.trim()}>{profile.busy ? 'Đang lưu…' : 'Lưu thay đổi'}</button>
            </div></div>
          </form>
        </section>
        <section className="app-card profile-card">
          <div className="profile-section-heading"><h2>Bảo mật</h2><p>Đổi mật khẩu để bảo vệ tài khoản của bạn.</p></div>
          <form className="app-form profile-form" onSubmit={changePassword}>
            <fieldset disabled={busy}>
              <PasswordField label="Mật khẩu hiện tại" name="profile-current-password" value={current} onChange={value => {setCurrent(value); password.clearFeedback();}} autoComplete="current-password"/>
              <PasswordField label="Mật khẩu mới" name="profile-new-password" value={next} onChange={value => {setNext(value); password.clearFeedback();}} autoComplete="new-password"/>
              <PasswordField label="Xác nhận mật khẩu mới" name="profile-confirm-password" value={confirm} onChange={value => {setConfirm(value); password.clearFeedback();}} autoComplete="new-password"/>
            </fieldset>
            <p className="subtle profile-hint">Mật khẩu tối thiểu 8 ký tự. Sau khi đổi mật khẩu, các phiên đăng nhập sẽ kết thúc và bạn cần đăng nhập lại.</p>
            <Feedback error={password.error || passwordError}/>
            <div className="profile-form-footer"><span/><button className="accent" disabled={busy || !current || !next || next !== confirm || !!passwordError}>{password.busy ? 'Đang cập nhật…' : 'Đổi mật khẩu'}</button></div>
          </form>
        </section>
        <section className="app-card profile-card">
          <div className="profile-section-heading"><h2>Phiên đăng nhập</h2><p>Quản lý phiên đăng nhập trên trình duyệt này.</p></div>
          <div className="profile-session"><div><strong>Phiên hiện tại</strong><span className="subtle">Đang hoạt động</span></div><button className="profile-logout" disabled={busy} onClick={onLogout}><NavIcon name="logout"/>{signingOut ? 'Đang đăng xuất…' : 'Đăng xuất'}</button></div>
        </section>
      </div>
    </div>
  </Page>;
}

function GlobalSearch({revision, onClose, onDocument, onWorkspace, onNote, onHistory}: {revision: number; onClose: () => void; onDocument: OpenDocument; onWorkspace: (id: string) => void; onNote: (id: string) => void; onHistory: (item: GlobalHistoryItem) => void}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [query, setQuery] = useState('');
  const [historyQuery, setHistoryQuery] = useState('');
  const docs = useData(() => api.documents(), revision);
  const workspaces = useData(api.workspaces, revision);
  const notes = useData(() => api.knowledge(), revision);
  const history = useData(() => historyQuery ? api.allHistory(historyQuery) : Promise.resolve([]), revision, historyQuery);
  useEffect(() => {if (dialog.current && !dialog.current.open) dialog.current.showModal();}, []);
  useEffect(() => {
    const timer = window.setTimeout(() => setHistoryQuery(query.trim()), 300);
    return () => window.clearTimeout(timer);
  }, [query]);
  const key = searchKey(query);
  const results: {id: string; title: string; description: string; icon: IconName; open: () => void}[] = [
    ...(docs.data || []).filter(item => searchKey(item.title).includes(key)).slice(0, 6).map(item => ({id: item.document_id, title: item.title, description: `PDF · ${item.page_count} trang`, icon: 'file' as const, open: () => onDocument(item.document_id)})),
    ...(workspaces.data || []).filter(item => searchKey(item.name + ' ' + item.description).includes(key)).slice(0, 4).map(item => ({id: item.workspace_id, title: item.name, description: `Workspace · ${item.document_count} tài liệu`, icon: 'workspaces' as const, open: () => onWorkspace(item.workspace_id)})),
    ...(notes.data || []).filter(item => searchKey(item.title + ' ' + item.content).includes(key)).slice(0, 4).map(item => ({id: item.entry_id, title: item.title, description: 'Sổ tay kiến thức', icon: 'knowledge' as const, open: () => onNote(item.entry_id)})),
    ...(historyQuery === query.trim() && !history.loading ? history.data || [] : []).slice(0, 5).map(item => ({id: item.query_id, title: item.question, description: item.document_title, icon: 'history' as const, open: () => onHistory(item)})),
  ];
  const loading = docs.loading || workspaces.loading || notes.loading || history.loading || historyQuery !== query.trim();
  return <dialog ref={dialog} className="global-search-dialog" onCancel={onClose} onClick={event => {if (event.target === event.currentTarget) onClose();}} aria-label="Tìm kiếm toàn hệ thống">
    <div className="search-dialog-header"><NavIcon name="search"/><input autoFocus type="search" placeholder="Tìm kiếm trong PDFsmarter…" aria-label="Tìm kiếm toàn hệ thống" value={query} onChange={event => setQuery(event.target.value)}/><button onClick={onClose} aria-label="Đóng tìm kiếm">Esc</button></div>
    <div className="search-dialog-results"><Feedback loading={loading} error={docs.error || workspaces.error || notes.error || history.error}/>{results.map(item => <button key={item.icon + item.id} className="search-result" onClick={() => {onClose(); item.open();}}><span className="home-row-icon"><NavIcon name={item.icon}/></span><span><strong>{item.title}</strong><small>{item.description}</small></span><span aria-hidden="true">›</span></button>)}{!loading && !results.length && <p className="empty">Không tìm thấy kết quả.</p>}</div>
  </dialog>;
}

function SignedIn({user, onProfile, onSignOut}: {user: UserProfile; onProfile: (user: UserProfile) => void; onSignOut: (notice?: string) => void}) {
  const workspaceKey = `mldi-workspace:${user.user_id}`;
  const [screen, setScreen] = useState<Screen>(() => localStorage.getItem(`${workspaceKey}:active`) === 'true' ? 'workspaces' : 'home');
  const [workspaceId, setWorkspaceId] = useState(() => localStorage.getItem(workspaceKey) || '');
  const [readerFromWorkspace, setReaderFromWorkspace] = useState(false);
  useEffect(() => {localStorage.setItem(workspaceKey, workspaceId);}, [workspaceKey, workspaceId]);
  useEffect(() => {localStorage.setItem(`${workspaceKey}:active`, String(screen === 'workspaces' || (screen === 'reader' && readerFromWorkspace)));}, [workspaceKey, screen, readerFromWorkspace]);
  const [noteId, setNoteId] = useState('');
  const [collapsed, setCollapsed] = useState(false);
  const [libraryHidden, setLibraryHidden] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  useEffect(() => {
    function shortcut(event: KeyboardEvent) {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        setSearchOpen(value => !value);
      }
    }
    window.addEventListener('keydown', shortcut);
    return () => window.removeEventListener('keydown', shortcut);
  }, []);
  const [revision, setRevision] = useState(0);
  const [reader, setReader] = useState<{key: number; id: string | null; archived: boolean; history: GlobalHistoryItem | null} | null>(null);
  const uploadPicker = useRef<HTMLInputElement>(null);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [readerUploading, setReaderUploading] = useState(false);
  const [workspaceUploading, setWorkspaceUploading] = useState(false);
  const [settings, setSettings] = useState<AppSettings>(defaultSettings);
  const [systemDark, setSystemDark] = useState(() => window.matchMedia('(prefers-color-scheme: dark)').matches);
  useEffect(() => {
    const media = window.matchMedia('(prefers-color-scheme: dark)');
    const update = () => setSystemDark(media.matches);
    media.addEventListener('change', update);
    return () => media.removeEventListener('change', update);
  }, []);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const [signingOut, setSigningOut] = useState(false);
  const refresh = () => setRevision(value => value + 1);
  useEffect(() => {let active = true; api.settings().then(value => {if (active) setSettings({...defaultSettings, ...value});}).catch(error => {if (active) setError(message(error));}); return () => {active = false;};}, []);
  function navigate(next: Screen) {
    setNoteId('');
    if (next === 'reader') setReader(previous => previous || {key: 0, id: null, archived: false, history: null});
    if (next !== screen) setCollapsed(next === 'reader');
    setScreen(next);
  }
  const open: OpenDocument = (id, archived = false, history) => {
    if (readerUploading || uploadFile) {setNotice('PDF đang được tải hoặc xử lý. Hãy mở tài liệu khác sau khi tác vụ hoàn tất.'); navigate('reader'); return;}
    setReader(previous => ({key: (previous?.key || 0) + 1, id, archived, history: history || null}));
    setReaderFromWorkspace(screen === 'workspaces');
    setCollapsed(true);
    setScreen('reader');
  };
  function openWorkspace(id: string) {
    if (workspaceUploading && id !== workspaceId) {setNotice('Workspace đang xử lý PDF. Hãy đợi trước khi chuyển workspace.'); return;}
    navigate('workspaces'); setWorkspaceId(id);
  }
  function chooseUpload() {
    if (workspaceUploading) {setNotice('Workspace đang tải PDF. Vui lòng đợi xử lý hoàn tất.'); return;}
    if (readerUploading || uploadFile || localStorage.getItem(`mldi-upload-job:${user.user_id}`)) {
      setNotice('Đang có tác vụ xử lý tài liệu.'); navigate('reader'); return;
    }
    uploadPicker.current?.click();
  }
  async function openSource(id: string, source?: GlobalHistoryItem | string) {
    try {
      const [active, archived] = await Promise.all([api.documents(), api.documents(true)]);
      const document = active.find(doc => doc.document_id === id) ?? archived.find(doc => doc.document_id === id);
      if (!document) throw new Error('Không tìm thấy tài liệu nguồn.');
      let history = typeof source === 'string' ? undefined : source;
      if (typeof source === 'string') {
        const turn = (await api.history(id)).find(item => item.query_id === source);
        if (turn) {
          const citedIds = turn.answer.metadata?.answer_evidence_ids;
          const focus = turn.answer.grounding_status === 'grounded' && Array.isArray(citedIds)
            ? turn.answer.evidence.find(item => citedIds.includes(item.evidence_id)
              && item.document_id === id && item.bbox && item.page >= 1 && item.page <= document.page_count)
            : undefined;
          history = {...turn, document_id: id, document_title: document.title, focus_evidence: focus};
        } else {
          setNotice('Lượt hỏi gốc không còn trong lịch sử. Đã mở tài liệu nguồn.');
        }
      }
      open(id, archived.some(doc => doc.document_id === id), history);
    } catch (error) {setError(message(error));}
  }
  function saveNote(payload: NoteDraft) {
    setError(''); setNotice('');
    void api.createKnowledge(payload).then(() => {setNotice('Đã lưu vào sổ tay kiến thức.'); refresh();}).catch(error => setError(message(error)));
  }
  async function logout() {
    setSigningOut(true); setError('');
    try {await api.logout(); onSignOut(user.is_guest ? 'Đã thoát chế độ khách.' : 'Đã đăng xuất.');}
    catch (error) {setError(message(error)); setSigningOut(false);}
  }
  return <div className={`account-app${collapsed ? ' sidebar-collapsed' : ''}`} data-theme={settings.theme === 'system' ? (systemDark ? 'dark' : 'light') : settings.theme}>
    <aside className="app-sidebar">
      <button className="brand-button" aria-label="PDFsmarter – Trang chủ" onClick={() => navigate('home')}><span className="brand-mark"><NavIcon name="reader"/></span><strong>PDFsmarter</strong></button>
      <nav className="app-navigation" aria-label="Điều hướng chính">{navigation.map(item => <button key={item.id} aria-label={item.label} title={item.label} aria-current={screen === item.id ? 'page' : undefined} onClick={() => navigate(item.id)}><NavIcon name={item.id}/><span>{item.label}</span></button>)}</nav>
      <div className="sidebar-footer"><button className="sidebar-profile" aria-label="Hồ sơ cá nhân" onClick={() => navigate('profile')}><UserAvatar user={user}/><span className="sidebar-user">{user.display_name}</span></button><button className="logout-button" disabled={signingOut} title="Đăng xuất" aria-label="Đăng xuất" onClick={() => void logout()}><NavIcon name="logout"/><span>Đăng xuất</span></button></div>
    </aside>
    <div className="app-content">
    <header className="app-header"><div className="header-location"><button className="sidebar-toggle" aria-label={collapsed ? 'Mở thanh điều hướng' : 'Thu gọn thanh điều hướng'} aria-expanded={!collapsed} onClick={() => setCollapsed(value => !value)}><NavIcon name="menu"/></button><span>{navigation.find(item => item.id === screen)?.label}</span></div><div className="header-actions">{screen === 'reader' && readerFromWorkspace && workspaceId && <button className="reader-library-toggle" onClick={() => navigate('workspaces')}>← Workspace</button>}<button className="header-profile" aria-label="Tìm kiếm (Ctrl+K)" title="Tìm kiếm (Ctrl+K)" onClick={() => setSearchOpen(true)}><NavIcon name="search"/></button>{screen === 'reader' && <button className="reader-library-toggle" aria-pressed={libraryHidden} onClick={() => setLibraryHidden(value => !value)}><NavIcon name="library"/>{libraryHidden ? 'Hiện tài liệu' : 'Ẩn tài liệu'}</button>}<button className="header-profile" onClick={() => navigate('profile')} aria-label="Mở hồ sơ"><UserAvatar user={user}/></button></div></header>
    {(notice || error) && <div className="app-banner"><Feedback error={error} notice={notice}/><button onClick={() => {setNotice(''); setError('');}} aria-label="Đóng thông báo">×</button></div>}
    <input ref={uploadPicker} type="file" accept="application/pdf,.pdf" hidden onChange={event => {const file = event.target.files?.[0]; event.target.value = ''; if (file) {setUploadFile(file); setLibraryHidden(false); navigate('reader');}}}/>
    {reader && <div className={`reader-panel${libraryHidden ? ' reader-library-hidden' : ''}`} hidden={screen !== 'reader'}><DocumentWorkspace key={reader.key} userId={user.user_id} initialArchived={reader.archived} onSaveAnswer={saveNote} onDataChanged={refresh} historySelection={reader.history} openDocumentId={reader.id} defaultTopK={settings.default_top_k} autoSaveNotes={settings.auto_save_notes} readerZoom={settings.reader_zoom} restoreReadingPage={settings.restore_reading_page} uploadFile={uploadFile} onUploadHandled={setUploadFile} onUploadBusyChange={setReaderUploading} externalUploadBusy={workspaceUploading}/></div>}
    {screen === 'home' && <Home user={user} revision={revision} refresh={refresh} navigate={navigate} open={open} openHistory={item => void openSource(item.document_id, item)} openWorkspace={openWorkspace} openNote={id => {navigate('knowledge'); setNoteId(id);}} onSearch={() => setSearchOpen(true)} onUpload={chooseUpload}/>}
    {screen === 'library' && <Library userId={user.user_id} revision={revision} refresh={() => {if (!readerUploading && !uploadFile) setReader(null); refresh();}} open={open} onUpload={chooseUpload}/>}
    {(screen === 'workspaces' || workspaceId) && <div hidden={screen !== 'workspaces'}><WorkspacePage key={workspaceId} revision={revision} refresh={refresh} open={(id, archived, history) => history ? void openSource(id, history) : open(id, archived)} selectedId={workspaceId} setSelectedId={id => {if (workspaceUploading && id !== workspaceId) {setNotice('Workspace đang xử lý PDF. Hãy đợi trước khi chuyển workspace.'); return;} setWorkspaceId(id);}} userId={user.user_id} topK={settings.default_top_k} uploadBlocked={readerUploading || !!uploadFile || !!localStorage.getItem(`mldi-upload-job:${user.user_id}`)} uploading={workspaceUploading} onUploadBusy={setWorkspaceUploading}/></div>}
    {screen === 'knowledge' && <KnowledgePage key={noteId} revision={revision} refresh={refresh} open={(id, queryId) => void openSource(id, queryId)} initialId={noteId} sort={settings.note_sort}/>}
    {screen === 'history' && <HistoryPage revision={revision} openHistory={item => void openSource(item.document_id, item)}/>}
    {screen === 'settings' && <SettingsPage settings={settings} onSettings={value => setSettings({...defaultSettings, ...value})} navigate={navigate}/>}
    {screen === 'profile' && (user.is_guest
      ? <Page title="Chế độ khách">
        <section className="app-card profile-card">
          <p>Dữ liệu được lưu riêng cho phiên khách này. Sau khi thoát, ông sẽ không mở lại được dữ liệu của phiên.</p>
          <button type="button" className="profile-logout" disabled={signingOut} onClick={() => void logout()}>Thoát chế độ khách</button>
        </section>
      </Page>
      : <ProfilePage user={user} onProfile={onProfile} onSignOut={onSignOut} onLogout={() => void logout()} signingOut={signingOut} onSettings={() => navigate('settings')} revision={revision}/>)}
    {searchOpen && <GlobalSearch revision={revision} onClose={() => setSearchOpen(false)} onDocument={open} onWorkspace={openWorkspace} onNote={id => {navigate('knowledge'); setNoteId(id);}} onHistory={item => void openSource(item.document_id, item)}/>}
    </div>
  </div>;
}

export default function AccountApp() {
  const [status, setStatus] = useState<AuthStatus | null>(null);
  const [error, setError] = useState('');
  const [authNotice, setAuthNotice] = useState('');
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let active = true;
    setError('');
    localStorage.removeItem('mldi-auth-token');
    api.authStatus().then(value => {if (active) setStatus(value);}).catch(error => {if (active) setError(message(error));});
    return () => {active = false;};
  }, [attempt]);
  const signOut = (notice = '') => {
    setAuthNotice(notice);
    setStatus(previous => ({has_account: previous?.has_account ?? false, authenticated: false, user: null}));
  };
  useEffect(() => {
    const expired = () => signOut('Phiên đăng nhập đã hết hạn. Vui lòng đăng nhập lại.');
    window.addEventListener('mldi-session-expired', expired);
    return () => window.removeEventListener('mldi-session-expired', expired);
  }, []);
  if (!status) return <div className="connection-page"><h1>PDFsmarter</h1><Feedback error={error} loading={!error}/>{error && <button onClick={() => setAttempt(value => value + 1)}>Thử kết nối lại</button>}</div>;
  const onProfile = (user: UserProfile) => {
    setAuthNotice('');
    setStatus(previous => ({has_account: !user.is_guest || !!previous?.has_account, authenticated: true, user}));
  };
  return status.authenticated && status.user
    ? <SignedIn key={status.user.user_id} user={status.user} onProfile={onProfile} onSignOut={signOut}/>
    : <AuthForm status={status} onLogin={onProfile} notice={authNotice}/>;
}
