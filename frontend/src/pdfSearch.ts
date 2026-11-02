/** Normalize PDF.js text spans and common hyphen variants before matching. */
export function normalizePdfText(value: string): string {
  return value.normalize('NFKC')
    .replace(/[\u00ad\u200b-\u200d\u2060]/g, '')
    .replace(/[\u2010-\u2015\u2212-]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
    .toLocaleLowerCase('vi');
}

export function pdfTextMatches(text: string, term: string): boolean {
  const source = normalizePdfText(text);
  const query = normalizePdfText(term);
  if (!query) return false;
  // PDF text content may split a code such as DACN-482 across several spans.
  return source.includes(query) || source.replace(/\s/g, '').includes(query.replace(/\s/g, ''));
}

/** Return every text-layer span participating in a match, even across span boundaries. */
export function pdfMatchingSpanIndices(spans: readonly string[], term: string): number[] {
  const query = normalizePdfText(term);
  if (!query) return [];

  const parts = spans.map(normalizePdfText);
  const source = parts.join(' ');
  const owners: number[] = [];
  parts.forEach((part, index) => {
    if (index) owners.push(-1); // The separator was inserted, not rendered in a span.
    for (let offset = 0; offset < part.length; offset++) owners.push(index);
  });

  const matches = new Set<number>();
  function collect(text: string, mapping: number[], needle: string) {
    if (!needle) return;
    let start = 0;
    while ((start = text.indexOf(needle, start)) !== -1) {
      for (let at = start; at < start + needle.length; at++) {
        if (mapping[at] >= 0) matches.add(mapping[at]);
      }
      start++;
    }
  }

  collect(source, owners, query);
  const compactOwners = owners.filter((_, index) => !/\s/.test(source[index]));
  collect(source.replace(/\s/g, ''), compactOwners, query.replace(/\s/g, ''));
  return [...matches].sort((a, b) => a - b);
}
