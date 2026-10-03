from __future__ import annotations

import json
from pathlib import Path

from .lexical import BM25Index
from .vector_store import NumpyVectorStore


class HierarchicalIndexer:
    def __init__(self, embedder=None):
        self.documents: dict[str, dict] = {}
        self.elements: dict[str, dict] = {}
        self._element_keys: dict[tuple[str, str], str] = {}
        self.lexical = BM25Index()
        self.embedder = embedder
        self.vectors = NumpyVectorStore()

    def index(self, document: dict) -> dict:
        document_id = document["document_id"]
        self.documents[document_id] = document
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
                }
            )
            self.elements[key] = stored
            self._element_keys[(document_id, evidence_id)] = key
            content = stored.get("content", "")
            self.lexical.add(key, content)
            if self.embedder is not None and content.strip():
                self.vectors.add(key, self.embedder.encode(content))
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
        hits = self.vectors.search(self.embedder.encode(query), max(k, len(self.elements)))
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
        indexer = cls(embedder=embedder)
        indexer.documents = payload.get("documents", {})
        indexer.elements = payload.get("elements", {})
        for key, item in indexer.elements.items():
            identity = (item["document_id"], item["evidence_id"])
            indexer._element_keys[identity] = key
            indexer.lexical.add(key, item.get("content", ""))
        for key, vector in payload.get("vectors", {}).items():
            indexer.vectors.add(key, vector)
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
