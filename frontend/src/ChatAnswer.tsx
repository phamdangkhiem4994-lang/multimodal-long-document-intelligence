import Markdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

function normalizeTable(text: string): string {
  const lines = text.trim().split(/\r?\n/);
  // Older extracted tables may omit the Markdown header separator.
  // Only convert standalone, rectangular pipe-delimited tables.
  if (lines.length < 3 || lines.some(line => !line.includes('|') || /```|~~~/.test(line))) return text;
  const rows = lines.map(line => line.trim().replace(/^\||\|$/g, '').split('|').map(cell => cell.trim()));
  const width = rows[0].length;
  if (width < 2 || rows.some(row => row.length !== width || row.some(cell => !cell))) return text;
  if (rows[0].some(cell => !/\p{L}/u.test(cell)) || rows[1].every(cell => /^:?-+:?$/.test(cell))) return text;
  return [lines[0], `| ${rows[0].map(() => '---').join(' | ')} |`, ...lines.slice(1)].join('\n');
}

export default function ChatAnswer({ text }: { text: string }) {
  return <div className="answer chat-answer">
    <Markdown remarkPlugins={[remarkGfm]} skipHtml components={{
      table: ({ children }) => <div className="chat-table-scroll" tabIndex={0} role="region" aria-label="Bảng trong câu trả lời"><table>{children}</table></div>,
      img: ({ alt }) => <span>{alt}</span>,
    }}>{normalizeTable(text)}</Markdown>
  </div>;
}
