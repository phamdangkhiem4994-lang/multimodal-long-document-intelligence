import { useId, useLayoutEffect, useRef, useState } from 'react';
import type { CSSProperties, KeyboardEvent, PointerEvent } from 'react';

function savedWidth(preferenceKey: string): number | null {
  try {
    const width = Number(localStorage.getItem(preferenceKey));
    return Number.isFinite(width) && width > 0 ? width : null;
  } catch {
    return null;
  }
}

export function useReaderChatResize(userId: string) {
  const preferenceKey = `mldi-reader-chat-width:${userId}`;
  const workspaceRef = useRef<HTMLElement>(null);
  const libraryRef = useRef<HTMLElement>(null);
  const chatId = useId();
  const [preferred, setPreferred] = useState(() => savedWidth(preferenceKey));
  const [layout, setLayout] = useState({width: 0, libraryWidth: 0});
  const [resizing, setResizing] = useState(false);
  const drag = useRef<{pointerId: number; x: number; width: number; latest: number} | null>(null);

  useLayoutEffect(() => {
    const workspace = workspaceRef.current;
    const library = libraryRef.current;
    if (!workspace || !library) return;
    const measure = () => {
      const width = workspace.clientWidth;
      const libraryWidth = library.offsetWidth;
      if (width) setLayout(previous => previous.width === width && previous.libraryWidth === libraryWidth
        ? previous : {width, libraryWidth});
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(workspace);
    observer.observe(library);
    return () => observer.disconnect();
  }, []);

  const min = Math.round(Math.min(275, Math.max(215, layout.width * .34)));
  const max = Math.max(min, Math.floor(Math.min(760, layout.width * .55, layout.width - layout.libraryWidth - 285)));
  const clamp = (width: number) => Math.max(min, Math.min(max, width));
  const width = clamp(preferred ?? Math.min(400, Math.round(layout.width * .30)));
  const style = layout.width ? {'--reader-chat-width': `${width}px`} as CSSProperties : undefined;

  function remember(value: number | null) {
    setPreferred(value);
    try {
      if (value === null) localStorage.removeItem(preferenceKey);
      else localStorage.setItem(preferenceKey, String(value));
    } catch {
      // The current width remains usable when browser storage is unavailable.
    }
  }

  function start(event: PointerEvent<HTMLDivElement>) {
    if (!event.isPrimary || event.button !== 0) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = {pointerId: event.pointerId, x: event.clientX, width, latest: width};
    setResizing(true);
  }

  function move(event: PointerEvent<HTMLDivElement>) {
    const active = drag.current;
    if (!active || active.pointerId !== event.pointerId) return;
    active.latest = clamp(active.width + active.x - event.clientX);
    setPreferred(active.latest);
  }

  function stop(event: PointerEvent<HTMLDivElement>) {
    const active = drag.current;
    if (!active || active.pointerId !== event.pointerId) return;
    drag.current = null;
    setResizing(false);
    if (active.latest !== active.width) remember(active.latest);
  }

  function keyDown(event: KeyboardEvent<HTMLDivElement>) {
    const step = event.shiftKey ? 64 : 24;
    const widths: Record<string, number> = {ArrowLeft: width + step, ArrowRight: width - step, Home: min, End: max};
    if (!Object.hasOwn(widths, event.key)) return;
    event.preventDefault();
    remember(clamp(widths[event.key]));
  }

  return {workspaceRef, libraryRef, chatId, resizing, style, handle: {
    role: 'separator',
    tabIndex: 0,
    'aria-label': 'Đổi chiều rộng Hỏi đáp AI',
    'aria-orientation': 'vertical' as const,
    'aria-controls': chatId,
    'aria-valuemin': min,
    'aria-valuemax': max,
    'aria-valuenow': width,
    'aria-valuetext': `${width} pixel`,
    title: 'Kéo để đổi chiều rộng Hỏi đáp AI. Bấm đúp để về mặc định.',
    onPointerDown: start, onPointerMove: move, onPointerUp: stop,
    onPointerCancel: stop, onLostPointerCapture: stop,
    onKeyDown: keyDown, onDoubleClick: () => remember(null),
  }};
}
