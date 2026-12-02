from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

import pymupdf

from .lexical import BM25Index
from .vector_store import create_vector_store
from app.ingestion.layout import declared_table_unit


class HierarchicalIndexer:
    RETRIEVAL_SCHEMA_VERSION = 4
    VISUAL_TYPES = {"figure", "chart", "table", "formula"}

    def __init__(self, embedder=None, visual_embedder=None, *, vector_store_provider: str = "numpy"):
        self.documents: dict[str, dict] = {}
        self.elements: dict[str, dict] = {}
        self._element_keys: dict[tuple[str, str], str] = {}
        self.lexical = BM25Index()
        self.embedder = embedder
        self.vector_store_provider = vector_store_provider.strip().lower()
        self.vectors = create_vector_store(self.vector_store_provider)
        self.visual_embedder = visual_embedder
        self.visual_elements: dict[str, dict] = {}
        self.visual_vectors = create_vector_store(self.vector_store_provider)

    def _encode_document(self, text: str) -> list[float]:
        if hasattr(self.embedder, "encode_document"):
            return self.embedder.encode_document(text)
        return self.embedder.encode(text)

    def _encode_query(self, text: str) -> list[float]:
        if hasattr(self.embedder, "encode_query"):
            return self.embedder.encode_query(text)
        return self.embedder.encode(text)

    def _embedding_identifier(self):
        return getattr(self.embedder, "identifier", None)

    def _visual_embedding_identifier(self):
        return getattr(self.visual_embedder, "identifier", None)

    def _visual_enabled(self) -> bool:
        return bool(
            self.visual_embedder is not None
            and getattr(self.visual_embedder, "enabled", True)
        )

    @staticmethod
    def _is_context_label(element: dict) -> bool:
        if element.get("type") == "heading":
            return True
        if element.get("type", "text") != "text":
            return False
        content = str(element.get("content", "")).strip()
        if not content or len(content) > 120:
            return False
        letters = [char for char in content if char.isalpha()]
        if not letters:
            return False
        uppercase_ratio = sum(char.isupper() for char in letters) / len(letters)
        return uppercase_ratio >= 0.8

    @classmethod
    def _context_paths(cls, document: dict) -> dict[str, list[str]]:
        section_titles = {}
        for section in document.get("sections", []):
            section_id = section.get("section_id") or section.get("id")
            title = str(section.get("title", "")).strip()
            if section_id and title:
                section_titles[section_id] = title

        paths: dict[str, list[str]] = {}
        active_labels: dict[str, str] = {}
        pages = sorted(document.get("pages", []), key=lambda page: page.get("number", 0))
        for page in pages:
            elements = list(page.get("elements", []))
            elements.sort(
                key=lambda item: (
                    float((item.get("bbox") or {}).get("y0", 0.0)),
                    float((item.get("bbox") or {}).get("x0", 0.0)),
                )
            )
            for element in elements:
                evidence_id = element.get("element_id")
                if not evidence_id:
                    continue
                section_id = str(element.get("section_id") or "__document__")
                section_title = section_titles.get(section_id, "")
                base = [section_title] if section_title else []
                content = str(element.get("content", "")).strip()

                if cls._is_context_label(element):
                    paths[evidence_id] = base
                    if content and content != section_title:
                        active_labels[section_id] = content
                    else:
                        active_labels.pop(section_id, None)
                    continue

                label = active_labels.get(section_id)
                paths[evidence_id] = [*base, *([label] if label else [])]
        return paths

    @staticmethod
    def _retrieval_text(item: dict) -> str:
        parts = [str(value).strip() for value in item.get("context_path", []) if str(value).strip()]
        content = str(item.get("content", "")).strip()
        if content:
            parts.append(content)
        caption = str(item.get("caption", "")).strip()
        if caption and caption != content:
            parts.append(caption)
        return "\n".join(parts)

    @staticmethod
    def _numbered_items(text: str) -> list[tuple[int, str]]:
        normalized = re.sub(r"\s+", " ", str(text)).strip()
        matches = list(re.finditer(r"(?<!\w)(\d{1,3})\.\s+", normalized))
        if len(matches) < 3:
            return []

        items: list[tuple[int, str]] = []
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(normalized)
            content = normalized[match.start() : end].strip()
            if content:
                items.append((int(match.group(1)), content))
        return items

    @classmethod
    def _item_level_evidence(cls, parent: dict) -> list[dict]:
        if parent.get("type", "text") != "text":
            return []
        items = cls._numbered_items(parent.get("content", ""))
        derived = []
        for ordinal, (number, content) in enumerate(items):
            evidence_id = f"{parent['evidence_id']}:item:{ordinal}:{number}"
            child = dict(parent)
            child.update(
                {
                    "element_id": evidence_id,
                    "evidence_id": evidence_id,
                    "content": content,
                    "level": "item",
                    "parent_id": parent["evidence_id"],
                    "source_element_id": parent["evidence_id"],
                    "item_number": number,
                    "related_evidence_ids": [parent["evidence_id"]],
                }
            )
            derived.append(child)
        return derived

    def _add_index_item(self, key: str, item: dict, deferred: list[tuple[str, str]] | None = None) -> None:
        self.elements[key] = item
        self._element_keys[(item["document_id"], item["evidence_id"])] = key
        retrieval_text = self._retrieval_text(item)
        self.lexical.add(key, retrieval_text)
        if self.embedder is not None and retrieval_text.strip():
            if deferred is not None:
                deferred.append((key, retrieval_text))
            else:
                self.vectors.add(key, self._encode_document(retrieval_text))

    @staticmethod
    def _page_bbox(page: dict) -> dict[str, float]:
        return {
            "x0": 0.0,
            "y0": 0.0,
            "x1": float(page.get("width", 0.0)),
            "y1": float(page.get("height", 0.0)),
        }

    def _visual_candidates(self, document: dict) -> list[tuple[str, dict]]:
        document_id = document["document_id"]
        candidates: list[tuple[str, dict]] = []
        for page in sorted(document.get("pages", []), key=lambda item: item.get("number", 0)):
            page_number = int(page.get("number", 0))
            page_evidence_id = f"{document_id}:page:{page_number}:visual"
            candidates.append(
                (
                    f"{document_id}:{page_evidence_id}",
                    {
                        "evidence_id": page_evidence_id,
                        "document_id": document_id,
                        "page": page_number,
                        "bbox": self._page_bbox(page),
                        "type": "page_image",
                        "content": str(page.get("raw_text", "")).strip(),
                        "caption": f"Trang {page_number}",
                        "level": "page",
                        "provenance": ["visual:page_render"],
                    },
                )
            )
            for element in page.get("elements", []):
                if element.get("type") not in self.VISUAL_TYPES or not element.get("bbox"):
                    continue
                evidence_id = element.get("element_id")
                if not evidence_id:
                    continue
                key = f"{document_id}:{evidence_id}"
                stored = dict(self.elements.get(key, element))
                stored.update(
                    {
                        "evidence_id": evidence_id,
                        "document_id": document_id,
                        "page": page_number,
                    }
                )
                provenance = list(stored.get("provenance", []))
                if "visual" not in provenance:
                    provenance.append("visual")
                stored["provenance"] = provenance
                candidates.append((key, stored))
        return candidates

    @staticmethod
    def _render_region(page, bbox: dict) -> bytes | None:
        rect = pymupdf.Rect(
            float(bbox.get("x0", 0.0)),
            float(bbox.get("y0", 0.0)),
            float(bbox.get("x1", 0.0)),
            float(bbox.get("y1", 0.0)),
        ) & page.rect
        if rect.is_empty or rect.width <= 0 or rect.height <= 0:
            return None
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(1.0, 1.0), clip=rect, alpha=False)
        return pixmap.tobytes("png")

    def _index_visual_document(self, document: dict, progress: Callable[[int, int], None] | None = None) -> int:
        if not self._visual_enabled():
            return 0
        source_path = document.get("source_path")
        if not source_path or not Path(source_path).exists():
            return 0
        indexed = 0
        candidates = self._visual_candidates(document)
        pending: list[tuple[int, str, dict, bytes]] = []

        def flush_pending() -> None:
            nonlocal indexed
            if not pending:
                return
            encode_many = getattr(self.visual_embedder, 'encode_images', None)
            images = [entry[3] for entry in pending]
            vectors = encode_many(images) if callable(encode_many) else [
                self.visual_embedder.encode_image(image) for image in images
            ]
            if len(vectors) != len(pending):
                raise ValueError('Visual embedder returned an incomplete batch')
            for (_, key, item, _), vector in zip(pending, vectors):
                self.visual_elements[key] = item
                self.visual_vectors.add(key, vector)
                indexed += 1
            if progress is not None:
                progress(pending[-1][0], len(candidates))
            pending.clear()

        with pymupdf.open(source_path) as pdf:
            for position, (key, item) in enumerate(candidates, start=1):
                page_number = int(item.get("page", 0))
                if page_number < 1 or page_number > len(pdf):
                    flush_pending()
                    if progress is not None:
                        progress(position, len(candidates))
                    continue
                image = self._render_region(pdf[page_number - 1], item.get("bbox") or {})
                if not image:
                    flush_pending()
                    if progress is not None:
                        progress(position, len(candidates))
                    continue
                pending.append((position, key, item, image))
                # Bound peak image/activation memory on laptops without a large GPU.
                if len(pending) >= 4:
                    flush_pending()
            flush_pending()
        return indexed

    def index(self, document: dict, progress: Callable[[str, int, int], None] | None = None) -> dict:
        document_id = document["document_id"]
        self.documents[document_id] = document
        context_paths = self._context_paths(document)
        elements_by_id = {
            element["element_id"]: dict(element)
            for element in document.get("elements", [])
        }
        for page in document.get("pages", []):
            for element in page.get("elements", []):
                element = dict(element)
                element.setdefault("page", page.get("number"))
                elements_by_id[element["element_id"]] = element

        deferred: list[tuple[str, str]] = []
        for element in elements_by_id.values():
            evidence_id = element["element_id"]
            key = f"{document_id}:{evidence_id}"
            stored = dict(element)
            stored.update(
                {
                    "evidence_id": evidence_id,
                    "document_id": document_id,
                    "level": "element",
                    "context_path": context_paths.get(evidence_id, []),
                }
            )
            self._add_index_item(key, stored, deferred)
            for child in self._item_level_evidence(stored):
                child_key = f"{document_id}:{child['evidence_id']}"
                self._add_index_item(child_key, child, deferred)
        # Keep batches small to bound RAM use with local E5 models.
        batch_size = 16
        for start in range(0, len(deferred), batch_size):
            batch = deferred[start:start + batch_size]
            if hasattr(self.embedder, "encode_documents"):
                vectors = self.embedder.encode_documents([item[1] for item in batch])
            else:
                vectors = [self._encode_document(item[1]) for item in batch]
            if len(vectors) != len(batch):
                raise ValueError("Text embedder returned an incomplete batch")
            for (key, _), vector in zip(batch, vectors):
                self.vectors.add(key, vector)
            if progress:
                progress('text', min(start + batch_size, len(deferred)), len(deferred))
        visual_elements = self._index_visual_document(
            document,
            progress=(lambda done, total: progress('visual', done, total)) if progress else None,
        )
        return {
            "document_id": document_id,
            "indexed": True,
            "elements": len(elements_by_id),
            "visual_elements": visual_elements,
        }

    def with_replaced_document(self, document: dict, progress=None) -> HierarchicalIndexer:
        identity = document["document_id"]
        if identity not in self.documents:
            raise KeyError(identity)
        candidate = HierarchicalIndexer(
            self.embedder, self.visual_embedder, vector_store_provider=self.vector_store_provider,
        )
        candidate.documents = {key: item for key, item in self.documents.items() if key != identity}
        for key, item in self.elements.items():
            if item["document_id"] != identity:
                candidate._add_index_item(key, item, deferred=[])
                if key in self.vectors.vectors:
                    candidate.vectors.add(key, self.vectors.vectors[key])
        for key, item in self.visual_elements.items():
            if item["document_id"] != identity:
                candidate.visual_elements[key] = item
                if key in self.visual_vectors.vectors:
                    candidate.visual_vectors.add(key, self.visual_vectors.vectors[key])
        candidate.index(document, progress=progress)
        return candidate

    def search_text(self, query: str, k: int = 5, document_id: str | None = None) -> list[dict]:
        hits = self.lexical.search(query, max(k, len(self.elements)))
        return self._hydrate(hits, k, document_id)

    def search_text_coverage(self, query: str, k: int = 5,
                             document_id: str | None = None) -> list[dict]:
        hits = self.lexical.search_coverage(query, max(k, len(self.elements)))
        return self._hydrate(hits, k, document_id)

    def search_vector(self, query: str, k: int = 5, document_id: str | None = None) -> list[dict]:
        if self.embedder is None or not self.vectors.vectors:
            return []
        hits = self.vectors.search(self._encode_query(query), max(k, len(self.elements)))
        return self._hydrate(hits, k, document_id)

    def search_visual(self, query: str, k: int = 5, document_id: str | None = None) -> list[dict]:
        if not self._visual_enabled() or not self.visual_vectors.vectors:
            return []
        hits = self.visual_vectors.search(
            self.visual_embedder.encode_query(query),
            max(k, len(self.visual_elements)),
        )
        hydrated = []
        for hit in hits:
            item = self.visual_elements[hit["id"]]
            if document_id is not None and item["document_id"] != document_id:
                continue
            hydrated.append(
                {
                    **item,
                    "id": item["evidence_id"],
                    "_index_key": hit["id"],
                    "score": hit["score"],
                }
            )
            if len(hydrated) == k:
                break
        return hydrated

    def related(self, evidence: list[dict]) -> list[dict]:
        related_items: list[dict] = []
        seen = {(item["document_id"], item["evidence_id"]) for item in evidence}
        for item in evidence:
            document_id = item["document_id"]
            for evidence_id in item.get("related_evidence_ids", []):
                identity = (document_id, evidence_id)
                key = self._element_keys.get(identity)
                if key is not None and identity not in seen:
                    related_items.append(dict(self.elements[key]))
                    seen.add(identity)
        return related_items

    def evidence(self, document_id: str, evidence_id: str) -> dict | None:
        key = self._element_keys.get((document_id, evidence_id))
        if key is not None and key in self.elements:
            return dict(self.elements[key])
        for item in self.visual_elements.values():
            if (
                item.get("document_id") == document_id
                and item.get("evidence_id") == evidence_id
            ):
                return dict(item)
        return None

    def _restore_legacy_table_units(self) -> None:
        """Fill missing native-table units from existing page text without re-embedding."""
        coordinates = ('x0', 'y0', 'x1', 'y1')
        for document_id, document in self.documents.items():
            for page in document.get('pages', []):
                elements = page.get('elements', [])
                tables = [item for item in elements
                          if item.get('type') == 'table'
                          and 'pdf_native:table' in item.get('provenance', [])
                          and 'unit' not in (item.get('metadata') or {})
                          and all(key in (item.get('bbox') or {}) for key in coordinates)]
                if not tables:
                    continue
                lines = [(tuple(item['bbox'][key] for key in coordinates), item.get('content') or '')
                         for item in elements if 'pdf_native:block' in item.get('provenance', [])
                         and all(key in (item.get('bbox') or {}) for key in coordinates)]
                for table in tables:
                    unit = declared_table_unit(tuple(table['bbox'][key] for key in coordinates), lines)
                    if not unit:
                        continue
                    evidence_id = table.get('element_id')
                    index_key = self._element_keys.get((document_id, evidence_id))
                    copies = [table, self.elements.get(index_key), self.visual_elements.get(index_key)]
                    copies.extend(item for item in document.get('elements', [])
                                  if item.get('element_id') == evidence_id)
                    for item in copies:
                        if item is not None and 'unit' not in (item.get('metadata') or {}):
                            item['metadata'] = {**(item.get('metadata') or {}), 'unit': unit}

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "retrieval_schema_version": self.RETRIEVAL_SCHEMA_VERSION,
            "embedding_identifier": self._embedding_identifier(),
            "visual_embedding_identifier": self._visual_embedding_identifier(),
            "documents": self.documents,
            "elements": self.elements,
            "visual_elements": self.visual_elements,
            "vectors": {
                key: vector.tolist() for key, vector in self.vectors.vectors.items()
            },
            "visual_vectors": {
                key: vector.tolist() for key, vector in self.visual_vectors.vectors.items()
            },
        }
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary.replace(target)
        return target

    @classmethod
    def load(
        cls, path: str | Path, embedder=None, visual_embedder=None, *,
        vector_store_provider: str = "numpy",
    ) -> "HierarchicalIndexer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise ValueError("Unsupported index version")
        saved_schema = payload.get("retrieval_schema_version", 0)
        if saved_schema != cls.RETRIEVAL_SCHEMA_VERSION and payload.get("documents"):
            indexer = cls(embedder=embedder, visual_embedder=visual_embedder,
                          vector_store_provider=vector_store_provider)
            for document in payload.get("documents", {}).values():
                indexer.index(document)
            indexer._restore_legacy_table_units()
            return indexer
        indexer = cls(embedder=embedder, visual_embedder=visual_embedder,
                      vector_store_provider=vector_store_provider)
        indexer.documents = payload.get("documents", {})
        indexer.elements = payload.get("elements", {})
        for key, item in indexer.elements.items():
            identity = (item["document_id"], item["evidence_id"])
            indexer._element_keys[identity] = key
        for document_id, document in indexer.documents.items():
            for evidence_id, context_path in indexer._context_paths(document).items():
                key = indexer._element_keys.get((document_id, evidence_id))
                if key is not None:
                    indexer.elements[key]["context_path"] = context_path
        for key, item in indexer.elements.items():
            indexer.lexical.add(key, indexer._retrieval_text(item))
        saved_identifier = payload.get("embedding_identifier")
        current_identifier = indexer._embedding_identifier()
        compatible_vectors = (
            saved_schema == indexer.RETRIEVAL_SCHEMA_VERSION
            and saved_identifier == current_identifier
        )
        if compatible_vectors:
            for key, vector in payload.get("vectors", {}).items():
                indexer.vectors.add(key, vector)
        elif embedder is not None:
            for key, item in indexer.elements.items():
                retrieval_text = indexer._retrieval_text(item)
                if retrieval_text.strip():
                    indexer.vectors.add(key, indexer._encode_document(retrieval_text))
        indexer.visual_elements = payload.get("visual_elements", {})
        saved_visual_identifier = payload.get("visual_embedding_identifier")
        current_visual_identifier = indexer._visual_embedding_identifier()
        compatible_visual_vectors = (
            saved_schema == indexer.RETRIEVAL_SCHEMA_VERSION
            and saved_visual_identifier == current_visual_identifier
        )
        if compatible_visual_vectors:
            for key, vector in payload.get("visual_vectors", {}).items():
                indexer.visual_vectors.add(key, vector)
        elif indexer._visual_enabled():
            indexer.visual_elements = {}
            for document in indexer.documents.values():
                indexer._index_visual_document(document)
        indexer._restore_legacy_table_units()
        return indexer

    def _hydrate(self, hits: list[dict], k: int, document_id: str | None) -> list[dict]:
        hydrated = []
        for hit in hits:
            item = self.elements[hit["id"]]
            if document_id is not None and item["document_id"] != document_id:
                continue
            hydrated.append(
                {
                    **item,
                    "id": item["evidence_id"],
                    "_index_key": hit["id"],
                    "score": hit["score"],
                }
            )
            if len(hydrated) == k:
                break
        return hydrated
