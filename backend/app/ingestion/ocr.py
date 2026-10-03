"""Offline, page-at-a-time OCR providers."""
import csv
import io
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .layout import box


class TesseractOCR:
    def __init__(self, language="vie+eng", executable=None, dpi=180, timeout=90, tessdata_dir=None):
        self.language = language
        self.executable = executable
        self.dpi = dpi
        self.timeout = timeout
        self.tessdata_dir = tessdata_dir

    def extract(self, page, clip=None):
        command = [str(self.executable or "tesseract")]
        config = ["--tessdata-dir", str(self.tessdata_dir)] if self.tessdata_dir else []
        kwargs = {"capture_output": True, "text": True, "encoding": "utf-8",
                  "timeout": self.timeout, "check": True}
        available = set(subprocess.run(command + config + ["--list-langs"], **kwargs)
                        .stdout.splitlines()[1:])
        missing = set(self.language.split("+")) - available
        if missing:
            raise RuntimeError("Missing Tesseract languages: " + ", ".join(sorted(missing)))
        import pymupdf
        region = (pymupdf.Rect(clip) & page.rect) if clip is not None else page.rect
        pixmap = page.get_pixmap(dpi=self.dpi, alpha=False, clip=region)
        with tempfile.TemporaryDirectory(prefix="mldi-ocr-") as temporary:
            image_path = Path(temporary) / "page.png"
            pixmap.save(str(image_path))
            result = subprocess.run(command + [str(image_path), "stdout", "-l", self.language]
                                    + config + ["-c", "tessedit_create_tsv=1"], **kwargs)
        rows = list(csv.DictReader(io.StringIO(result.stdout), delimiter="\t", quoting=csv.QUOTE_NONE))
        fields = ("text", "conf", "block_num", "par_num", "line_num", "left", "top", "width", "height")
        data = {field: [row[field] if field == "text" else float(row[field]) for row in rows]
                for field in fields}
        scale_x = 72 / self.dpi
        scale_y = 72 / self.dpi
        lines = {}
        for i, text in enumerate(data["text"]):
            if not text.strip() or float(data["conf"][i]) < 0:
                continue
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            lines.setdefault(key, []).append(i)
        elements = []
        for indices in lines.values():
            left = min(data["left"][i] for i in indices)
            top = min(data["top"][i] for i in indices)
            right = max(data["left"][i] + data["width"][i] for i in indices)
            bottom = max(data["top"][i] + data["height"][i] for i in indices)
            elements.append({
                "type": "paragraph",
                "content": " ".join(data["text"][i] for i in indices),
                "bbox": box(((left + pixmap.x) * scale_x, (top + pixmap.y) * scale_y,
                             (right + pixmap.x) * scale_x, (bottom + pixmap.y) * scale_y)),
                "provenance": ["ocr:tesseract"],
                "metadata": {"confidence": sum(float(data["conf"][i]) for i in indices)
                             / len(indices) / 100, "language": self.language},
            })
        return elements


def _known_tesseract_candidates() -> list[Path]:
    candidates: list[Path] = []
    for variable in ("ProgramFiles", "ProgramFiles(x86)"):
        root = os.getenv(variable)
        if root:
            candidates.append(Path(root) / "Tesseract-OCR" / "tesseract.exe")
    default_windows = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if default_windows not in candidates:
        candidates.append(default_windows)
    return candidates


def _resolve_tesseract(executable=None) -> Path | None:
    if executable:
        explicit = Path(executable)
        if explicit.is_file():
            return explicit
    discovered = shutil.which("tesseract")
    if discovered:
        return Path(discovered)
    return next((path for path in _known_tesseract_candidates() if path.is_file()), None)


def _local_tessdata(language: str) -> Path | None:
    candidate = Path(__file__).resolve().parents[3] / "data" / "ocr" / "tessdata"
    required = [candidate / f"{code}.traineddata" for code in language.split("+")]
    return candidate if required and all(path.is_file() for path in required) else None


def create_ocr(provider, language="vie+eng", executable=None, tessdata_dir=None):
    normalized = (provider or "none").strip().lower()
    if normalized == "auto":
        resolved = _resolve_tesseract(executable)
        if resolved is None:
            return None
        return TesseractOCR(
            language,
            resolved,
            tessdata_dir=Path(tessdata_dir) if tessdata_dir else _local_tessdata(language),
        )
    if normalized == "tesseract":
        return TesseractOCR(
            language,
            _resolve_tesseract(executable) or executable,
            tessdata_dir=Path(tessdata_dir) if tessdata_dir else _local_tessdata(language),
        )
    if normalized in {"noop", "none"}:
        return None
    raise ValueError(f"Unsupported OCR provider: {provider}")
