import { useEffect, useRef, useState } from 'react';
import type { PointerEvent } from 'react';
import { getDocument, GlobalWorkerOptions, TextLayer } from 'pdfjs-dist';
import type { PDFDocumentProxy, RenderTask } from 'pdfjs-dist';
import workerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url';
import 'pdfjs-dist/web/pdf_viewer.css';
import './pdf-viewer.css';
import { api } from './api';
import type { DocumentSummary, Evidence } from './contracts';
import { pdfMatchingSpanIndices, pdfTextMatches } from './pdfSearch';

GlobalWorkerOptions.workerSrc = workerUrl;

interface Props { document: DocumentSummary; pageNumber: number; highlight: Evidence | null; onPage: (n: number) => void; defaultZoom: number; outlineJump: number }
export default function PDFViewer({document, pageNumber, highlight, onPage, defaultZoom, outlineJump}: Props) {
  const [pdf, setPdf] = useState<PDFDocumentProxy | null>(null);
  const [zoom, setZoom] = useState(defaultZoom / 100);
  const [panOverride, setPanOverride] = useState<boolean | null>(null);
  const [dragging, setDragging] = useState(false);
  const drag = useRef<{id: number; x: number; y: number; left: number; top: number} | null>(null);
  const panEnabled = panOverride ?? zoom > 1;
  useEffect(() => setZoom(defaultZoom / 100), [defaultZoom, document.document_id]);
  const [fitWidth, setFitWidth] = useState(600);
  const [dimensions, setDimensions] = useState({width: 600, height: 800, sourceWidth:600, sourceHeight:800});
  const [rendered, setRendered] = useState(false);
  const [renderVersion, setRenderVersion] = useState(0);
  const [error, setError] = useState('');
  const [term, setTerm] = useState('');
  const [searchedTerm, setSearchedTerm] = useState('');
  const [foundPages, setFoundPages] = useState<number[]>([]);
  const [searching, setSearching] = useState(false);
  const [searched, setSearched] = useState(false);
  const [draftPage, setDraftPage] = useState(String(pageNumber));
  const canvas = useRef<HTMLCanvasElement>(null);
  const textContainer = useRef<HTMLDivElement>(null);
  const viewport = useRef<HTMLDivElement>(null);
  const overlay = useRef<HTMLDivElement>(null);
  const searchToken = useRef(0);

  useEffect(() => {setDraftPage(String(pageNumber));}, [pageNumber]);
  useEffect(() => {
    if (!outlineJump) return;
    searchToken.current++;
    setSearching(false);
    setSearchedTerm('');
    viewport.current?.scrollTo({top: 0, left: 0});
  }, [outlineJump]);
  useEffect(() => {
    const observer = new ResizeObserver(entries => setFitWidth(Math.max(200, entries[0].contentRect.width - 30)));
    if(viewport.current) observer.observe(viewport.current);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    setPdf(null); setError(''); setRendered(false); setFoundPages([]); setSearched(false); setTerm(''); setSearchedTerm(''); setSearching(false);
    setPanOverride(null); setDragging(false); drag.current = null;
    searchToken.current++;
    let active = true;
    const controller = new AbortController();
    let loading: ReturnType<typeof getDocument> | undefined;
    async function load() {
      try {
        const response = await fetch(api.pdfData(document.document_id), {signal:controller.signal});
        if(!response.ok) throw new Error(`PDF gốc không có hoặc không truy cập được (${response.status})`);
        const bytes = new Uint8Array(await response.arrayBuffer());
        if(!active) return;
        loading = getDocument({data:bytes, cMapUrl:'/pdfjs/cmaps/', cMapPacked:true,
          standardFontDataUrl:'/pdfjs/standard_fonts/', wasmUrl:'/pdfjs/wasm/'});
        const value = await loading.promise;
        if(active) setPdf(value);
      } catch(e) {if(active) {console.error('PDF load failure', (e as Error).stack); setError(`Không mở được PDF: ${(e as Error).message}`);}}
    }
    void load();
    return () => {active = false; controller.abort(); searchToken.current++; void loading?.destroy();};
  }, [document.document_id]);

  useEffect(() => {
    if(!pdf) return;
    let active = true;
    let rendering: RenderTask | undefined;
    let layer: TextLayer | undefined;
    setError('');
    async function render() {
      try {
        const [page, metadata] = await Promise.all([pdf!.getPage(pageNumber), api.page(document.document_id, pageNumber)]);
        if(!active || !canvas.current || !textContainer.current) return;
        const base = page.getViewport({scale:1});
        const scale = fitWidth / base.width * zoom;
        const view = page.getViewport({scale});
        const ratio = Math.min(window.devicePixelRatio || 1, 2);
        // Render offscreen first; never clear or hide the currently visible page.
        const nextCanvas = window.document.createElement('canvas');
        nextCanvas.width = Math.floor(view.width * ratio);
        nextCanvas.height = Math.floor(view.height * ratio);
        rendering = page.render({canvas:nextCanvas, viewport:view, transform:[ratio,0,0,ratio,0,0]});
        await rendering.promise;
        if(!active) return;
        const nextText = window.document.createElement('div');
        nextText.className = 'textLayer';
        nextText.style.setProperty('--scale-factor', String(scale));
        nextText.style.setProperty('--total-scale-factor', String(scale));
        layer = new TextLayer({textContentSource: await page.getTextContent(), container:nextText, viewport:view});
        await layer.render();
        if(!active) return;
        if(searchedTerm) {
          const spanIndices = pdfMatchingSpanIndices(layer.textDivs.map(span => span.textContent || ''), searchedTerm);
          for(const index of spanIndices) layer.textDivs[index]?.classList.add('pdf-search-match');
        }
        const visibleCanvas = canvas.current;
        const visibleText = textContainer.current;
        if(!visibleCanvas || !visibleText) return;
        visibleCanvas.width = nextCanvas.width;
        visibleCanvas.height = nextCanvas.height;
        visibleCanvas.style.width = `${view.width}px`;
        visibleCanvas.style.height = `${view.height}px`;
        visibleCanvas.getContext('2d')!.drawImage(nextCanvas, 0, 0);
        visibleText.replaceChildren(...nextText.childNodes);
        visibleText.style.setProperty('--scale-factor', String(scale));
        visibleText.style.setProperty('--total-scale-factor', String(scale));
        setDimensions({width:view.width,height:view.height,sourceWidth:metadata.width,sourceHeight:metadata.height});
        setRendered(true);
        setRenderVersion(version => version + 1);
      } catch(e) {if(active) setError(`Không hiển thị được trang: ${(e as Error).message}`);}
    }
    void render();
    return () => {active = false; rendering?.cancel(); layer?.cancel();};
  }, [pdf, pageNumber, zoom, fitWidth, document.document_id, searchedTerm]);

  useEffect(() => {
    if(!rendered || !viewport.current) return;
    const target = highlight?.page === pageNumber ? overlay.current
      : textContainer.current?.querySelector<HTMLElement>('.pdf-search-match');
    if(target) {
      const rect = target.getBoundingClientRect();
      const frame = viewport.current.getBoundingClientRect();
      viewport.current.scrollTo({top:viewport.current.scrollTop + rect.top - frame.top
        - viewport.current.clientHeight/2 + rect.height/2,
        left:viewport.current.scrollLeft + rect.left - frame.left
        - viewport.current.clientWidth/2 + rect.width/2, behavior:'smooth'});
    }
  }, [rendered, renderVersion, highlight, pageNumber, searchedTerm]);

  async function findText() {
    if(!pdf || !term.trim()) return;
    const token = ++searchToken.current;
    const value = term.trim();
    setSearching(true); setSearched(false); setFoundPages([]); setSearchedTerm(value);
    const matches: number[] = [];
    try {
      for(let n = 1; n <= pdf.numPages; n++) {
        const page = await pdf.getPage(n);
        const text = await page.getTextContent();
        if(searchToken.current !== token) return;
        const joined = text.items.map(item => 'str' in item ? item.str : '').join(' ');
        if(pdfTextMatches(joined, value)) matches.push(n);
      }
      if(searchToken.current !== token) return;
      setFoundPages(matches); setSearched(true);
      if(matches.length) onPage(matches[0]);
    } catch(e) {if(searchToken.current === token) setError((e as Error).message);}
    finally {if(searchToken.current === token) setSearching(false);}
  }
  const bbox = highlight?.page === pageNumber && highlight.document_id === document.document_id ? highlight.bbox : null;

  function startPan(event: PointerEvent<HTMLDivElement>) {
    const frame = viewport.current;
    if (!panEnabled || !rendered || event.pointerType !== 'mouse' || event.button !== 0 || !frame
        || (frame.scrollWidth <= frame.clientWidth && frame.scrollHeight <= frame.clientHeight)) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = {id: event.pointerId, x: event.clientX, y: event.clientY,
      left: frame.scrollLeft, top: frame.scrollTop};
    setDragging(true);
  }

  function movePan(event: PointerEvent<HTMLDivElement>) {
    const start = drag.current;
    const frame = viewport.current;
    if (!start || start.id !== event.pointerId || !frame) return;
    frame.scrollLeft = start.left + start.x - event.clientX;
    frame.scrollTop = start.top + start.y - event.clientY;
  }

  function stopPan(event: PointerEvent<HTMLDivElement>) {
    if (drag.current?.id !== event.pointerId) return;
    drag.current = null;
    setDragging(false);
  }

  return <div className="pdf-reader">
    <div className="pdf-toolbar">
      <button aria-label="Trang trước" disabled={pageNumber <= 1} onClick={() => onPage(pageNumber-1)}>←</button>
      <form onSubmit={e => {e.preventDefault(); const n = Number(draftPage); if(Number.isInteger(n) && n >= 1 && n <= document.page_count) onPage(n); else setDraftPage(String(pageNumber));}}>
        <label>Trang <input aria-label="Số trang" type="number" min={1} max={document.page_count} value={draftPage} onChange={e => setDraftPage(e.target.value)}/></label> / {document.page_count}
      </form>
      <button aria-label="Trang sau" disabled={pageNumber >= document.page_count} onClick={() => onPage(pageNumber+1)}>→</button>
      <button aria-label="Thu nhỏ" disabled={zoom <= .5} onClick={() => setZoom(z => Math.max(.5,z-.25))}>−</button>
      <span aria-label="Mức phóng to">{Math.round(zoom*100)}%</span>
      <button aria-label="Phóng to" disabled={zoom >= 2.5} onClick={() => setZoom(z => Math.min(2.5,z+.25))}>+</button>
      <button onClick={() => setZoom(1)}>Vừa chiều rộng</button>
      <button type="button" className="pdf-pan-toggle" aria-pressed={panEnabled}
        title={panEnabled ? 'Tắt kéo trang để chọn chữ' : 'Giữ chuột trái và kéo để di chuyển trang'}
        onClick={() => setPanOverride(!panEnabled)}>Kéo trang</button>
    </div>
    <form className="pdf-find" onSubmit={e => {e.preventDefault(); void findText();}}>
      <input aria-label="Tìm chữ trong PDF" placeholder="Tìm chữ trong PDF…" value={term} onChange={e => setTerm(e.target.value)}/>
      <button disabled={!pdf || !term.trim() || searching}>Tìm chữ</button>
      {searching && <button type="button" onClick={() => {searchToken.current++; setSearching(false);}}>Dừng tìm</button>}
    </form>
    {searching && <p role="status" className="subtle">Đang tìm trong các trang…</p>}
    {searched && <div className="pdf-results" role="status">{foundPages.length ? <>Tìm thấy ở trang: {foundPages.map(n => <button key={n} onClick={() => onPage(n)}>{n}</button>)}</> : 'Không tìm thấy cụm từ trong văn bản PDF. Nếu tài liệu là bản scan, hãy thử hỏi đáp OCR.'}</div>}
    {error && <p role="alert" className="error">{error}</p>}
    <div className="pdf-scroll" ref={viewport}>
      {!rendered && !error && <p role="status" className="subtle">Đang hiển thị PDF…</p>}
      <div className={`pdf-paper${panEnabled ? ' pdf-pan-enabled' : ''}${dragging ? ' pdf-panning' : ''}`}
        onPointerDown={startPan} onPointerMove={movePan} onPointerUp={stopPan}
        onPointerCancel={stopPan} onLostPointerCapture={stopPan}
        style={{width:dimensions.width,height:dimensions.height,visibility:rendered?'visible':'hidden'}}>
        <canvas ref={canvas} aria-label={`Trang PDF ${pageNumber}`}/>
        <div ref={textContainer} className="textLayer"/>
        {bbox && <div ref={overlay} data-testid="evidence-highlight" className="highlight pdf-evidence" style={{left:`${bbox.x0/dimensions.sourceWidth*100}%`,top:`${bbox.y0/dimensions.sourceHeight*100}%`,width:`${(bbox.x1-bbox.x0)/dimensions.sourceWidth*100}%`,height:`${(bbox.y1-bbox.y0)/dimensions.sourceHeight*100}%`}}/>}
      </div>
    </div>
  </div>;
}
