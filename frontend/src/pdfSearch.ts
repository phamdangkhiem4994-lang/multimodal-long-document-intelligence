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
