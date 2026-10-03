from __future__ import annotations

import json
import re
from pathlib import Path

from .lexical import BM25Index
from .vector_store import NumpyVectorStore


class HierarchicalIndexer:
    RETRIEVAL_SCHEMA_VERSION = 3

    def __init__(self, embedder=None):
        self.documents: dict[str, dict] = {}
        self.elements: dict[str, dict] = {}
        self._element_keys: dict[tuple[str, str], str] = {}
        self.lexical = BM25Index()
        self.embedder = embedder
        self.vectors = NumpyVectorStore()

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

    def _add_index_item(self, key: str, item: dict) -> None:
        self.elements[key] = item
        self._element_keys[(item["document_id"], item["evidence_id"])] = key
        retrieval_text = self._retrieval_text(item)
        self.lexical.add(key, retrieval_text)
        if self.embedder is not None and retrieval_text.strip():
            self.vectors.add(key, self._encode_document(retrieval_text))

    def index(self, document: dict) -> dict:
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
            self._add_index_item(key, stored)
            for child in self._item_level_evidence(stored):
                child_key = f"{document_id}:{child['evidence_id']}"
                self._add_index_item(child_key, child)
        return {
            "document_id": document_id,
            "indexed": True,
            "elements": len(elements_by_id),
        }

    def search_text(self, query: str, k: int = 5, document_id: str | None = None) -> list[dict]:
        hits = self.lexical.search(query, max(k, len(self.elements)))
        return self._hydrate(hits, k, document_id)

    def search_vector(self, query: str, k: int = 5, document_id: str | None = None) -> list[dict]:
        if self.embedder is None or not self.vectors.vectors:
            return []
        hits = self.vectors.search(self._encode_query(query), max(k, len(self.elements)))
        return self._hydrate(hits, k, document_id)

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

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "retrieval_schema_version": self.RETRIEVAL_SCHEMA_VERSION,
            "embedding_identifier": self._embedding_identifier(),
            "documents": self.documents,
            "elements": self.elements,
            "vectors": {
                key: vector.tolist() for key, vector in self.vectors.vectors.items()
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
    def load(cls, path: str | Path, embedder=None) -> "HierarchicalIndexer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise ValueError("Unsupported index version")
        saved_schema = payload.get("retrieval_schema_version", 0)
        if saved_schema != cls.RETRIEVAL_SCHEMA_VERSION and payload.get("documents"):
            indexer = cls(embedder=embedder)
            for document in payload.get("documents", {}).values():
                indexer.index(document)
            return indexer
        indexer = cls(embedder=embedder)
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
