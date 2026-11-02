import assert from 'node:assert/strict';
import { test } from 'node:test';
import { pdfMatchingSpanIndices, pdfTextMatches } from '../src/pdfSearch.ts';

test('highlights all spans containing a multi-span phrase', () => {
  const spans = ['Hệ thống', 'tra cứu', 'Cơ sở dữ liệu'];
  assert.ok(pdfTextMatches(spans.join(' '), 'tra cứu Cơ sở'));
  assert.deepEqual(pdfMatchingSpanIndices(spans, 'tra cứu Cơ sở'), [1, 2]);
});

test('highlights split identifiers even when PDF.js inserts span breaks', () => {
  const spans = ['Định danh:', 'DACN-', '482', 'và', 'DACN482'];
  assert.ok(pdfTextMatches(spans.join(' '), 'DACN-482'));
  assert.deepEqual(pdfMatchingSpanIndices(spans, 'DACN-482'), [1, 2, 4]);
});

test('does not highlight a near-match and accepts empty queries', () => {
  assert.deepEqual(pdfMatchingSpanIndices(['Neo4j', 'frontend'], 'backend API'), []);
  assert.deepEqual(pdfMatchingSpanIndices(['Neo4j'], '  '), []);
});
