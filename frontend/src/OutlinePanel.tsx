import { useMemo, useState } from 'react';
import type { ReactElement } from 'react';
import type { OutlineEntry } from './contracts';
import './outline-panel.css';

interface Node extends OutlineEntry {
  index: number;
  children: Node[];
}

function outlineTree(entries: OutlineEntry[]): Node[] {
  const roots: Node[] = [];
  const parents: Node[] = [];
  entries.forEach((entry, index) => {
    const node: Node = {...entry, index, children: []};
    while (parents.length && parents[parents.length - 1].level >= node.level) parents.pop();
    (parents[parents.length - 1]?.children ?? roots).push(node);
    parents.push(node);
  });
  return roots;
}

const searchKey = (text: string) => text.toLocaleLowerCase('vi').normalize('NFD')
  .replace(/\p{Diacritic}/gu, '').replaceAll('đ', 'd').trim();

function matchingNodes(nodes: Node[], term: string): Node[] {
  return nodes.flatMap(node => {
    if (searchKey(node.title).includes(term)) return [node];
    const children = matchingNodes(node.children, term);
    return children.length ? [{...node, children}] : [];
  });
}

function containsEntry(node: Node, index: number): boolean {
  return node.index === index || node.children.some(child => containsEntry(child, index));
}

export default function OutlinePanel({entries, page, onPage}: {
  entries: OutlineEntry[];
  page: number;
  onPage: (page: number) => void;
}) {
  const roots = useMemo(() => outlineTree(entries), [entries]);
  const [search, setSearch] = useState('');
  const [expanded, setExpanded] = useState<Record<number, boolean>>({});
  const [chosen, setChosen] = useState<number | null>(null);
  const term = searchKey(search);
  const visible = term ? matchingNodes(roots, term) : roots;
  const current = chosen !== null && entries[chosen]?.page === page ? chosen
    : entries.reduce((active, entry, index) =>
      entry.page <= page && (active < 0 || entry.page >= entries[active].page) ? index : active, -1);

  function renderNodes(nodes: Node[]): ReactElement {
    return <ul>{nodes.map(node => {
      const open = !!term || (expanded[node.index] ?? (containsEntry(node, current) || (current < 0 && node.index === 0)));
      return <li key={node.index}>
        <div className="outline-row">
          {node.children.length > 0 && <button type="button" className="outline-toggle"
            aria-label={`${open ? 'Thu gọn' : 'Mở rộng'} ${node.title}`} aria-expanded={open} disabled={!!term}
            onClick={() => setExpanded(previous => ({...previous, [node.index]: !open}))}>›</button>}
          <button type="button" className="outline-entry" aria-current={node.index === current ? 'location' : undefined}
            title={`${node.title} · Trang PDF ${node.page}`}
            onClick={() => {setChosen(node.index); onPage(node.page);}}>
            <span>{node.title}</span><small aria-label={`Trang PDF ${node.page}`}>{node.page}</small>
          </button>
        </div>
        {node.children.length > 0 && open && renderNodes(node.children)}
      </li>;
    })}</ul>;
  }

  return <nav className="outline-panel" aria-label="Mục lục PDF">
    <input type="search" aria-label="Tìm trong mục lục" placeholder="Tìm trong mục lục…" value={search}
      onChange={event => setSearch(event.target.value)}/>
    {visible.length ? renderNodes(visible) : <p className="subtle" role="status">Không có mục nào khớp.</p>}
  </nav>;
}
