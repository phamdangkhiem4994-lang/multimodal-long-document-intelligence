# Multimodal Long-Document Intelligence

Offline-first Hierarchical Multimodal RAG for long-form complex PDFs such as
annual reports, scientific papers, theses and technical documents.

The system preserves physical document coordinates, logical hierarchy and
semantic relations so answers can be grounded back to source pages and
bounding boxes.

Implementation follows the design and task plan in docs/superpowers.

## Current vertical slice

The backend can now accept a native-text PDF, extract positioned text blocks,
index them with lexical retrieval (and an optional injected dense embedder),
then answer a query with document, page and bounding-box evidence.

```powershell
pip install -e ".[api,dev]"
uvicorn app.api.main:app --app-dir backend --reload
```

Upload and index a PDF:

```powershell
curl.exe -X POST http://127.0.0.1:8000/documents `
  -F "file=@E:\path\to\document.pdf;type=application/pdf"
```

Use the returned `document_id` to query it:

```powershell
$body = @{
  question = "What was the reported revenue?"
  document_id = "<document_id>"
  top_k = 5
} | ConvertTo-Json

Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/query `
  -ContentType "application/json" `
  -Body $body
```

Scanned PDFs still require the planned OCR/layout stage before they become
searchable. The current answer generator is an offline extractive baseline.

## Offline text embeddings and persistence

The default `hashing` provider needs no model and keeps the demo usable on a
fresh offline machine. To use a real Sentence Transformers model, copy the
complete model directory onto the machine first, then start the API with:

```powershell
$env:MLDI_TEXT_EMBEDDING_PROVIDER = "sentence-transformers"
$env:MLDI_TEXT_EMBEDDING_MODEL = "E:\DACN\models\text-embedding"
$env:MLDI_TEXT_EMBEDDING_DEVICE = "cpu"
$env:MLDI_DATA_DIR = "E:\DACN\data"

uvicorn app.api.main:app --app-dir backend --reload
```

Set the device to `cuda` on the development PC after confirming the selected
model fits VRAM. The adapter always uses `local_files_only=True`; a missing
local model fails at startup instead of downloading files during a demo.

The lexical index, vector embeddings and evidence metadata are persisted to
`$MLDI_DATA_DIR/indexes/hierarchical-index.json` and restored on restart.

