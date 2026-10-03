from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True, slots=True)
class HardwareInfo:
    ram_gb: float
    cpu_threads: int
    gpu_name: str | None = None
    vram_gb: float | None = None


class ModelNotInstalledError(RuntimeError):
    def __init__(self, profile_id: str, missing_model_ids: list[str]) -> None:
        self.profile_id = profile_id
        self.missing_model_ids = missing_model_ids
        super().__init__(
            f"Profile {profile_id!r} requires missing models: {', '.join(missing_model_ids)}"
        )


class UnknownProfileError(ValueError):
    pass


class ModelManager:
    """Small local model catalog with Ollama-like install/select semantics."""

    MODELS = (
        {
            "id": "hashing-lite",
            "kind": "embedding",
            "label": "Hashing Lite",
            "description": "Embedding tích hợp, rất nhẹ, chạy CPU và không cần tải.",
            "provider": "hashing",
            "repo_id": None,
            "directory": None,
            "size_hint_mb": 0,
        },
        {
            "id": "multilingual-e5-small",
            "kind": "embedding",
            "label": "Multilingual E5 Small",
            "description": "Embedding đa ngôn ngữ cân bằng cho tài liệu Việt/Anh.",
            "provider": "auto-e5",
            "repo_id": "intfloat/multilingual-e5-small",
            "directory": "text-embedding",
            "size_hint_mb": 470,
        },
        {
            "id": "multilingual-e5-base",
            "kind": "embedding",
            "label": "Multilingual E5 Base",
            "description": "Embedding lớn hơn, ưu tiên chất lượng trên máy nhiều RAM/VRAM.",
            "provider": "auto-e5",
            "repo_id": "intfloat/multilingual-e5-base",
            "directory": "text-embedding-e5-base",
            "size_hint_mb": 1100,
        },
        {
            "id": "heuristic-reranker",
            "kind": "reranker",
            "label": "Heuristic Reranker",
            "description": "Reranker tích hợp, nhẹ và không cần model ML.",
            "provider": "heuristic",
            "repo_id": None,
            "directory": None,
            "size_hint_mb": 0,
        },
        {
            "id": "mmarco-minilm-reranker",
            "kind": "reranker",
            "label": "mMARCO MiniLM Reranker",
            "description": "CrossEncoder đa ngôn ngữ cho xếp hạng bằng chứng chính xác hơn.",
            "provider": "cross-encoder",
            "repo_id": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
            "directory": "reranker",
            "size_hint_mb": 470,
        },
        {
            "id": "visual-disabled",
            "kind": "visual_embedding",
            "label": "Visual Off",
            "description": "Tắt visual retrieval để tiết kiệm RAM/VRAM trên máy yếu.",
            "provider": "none",
            "repo_id": None,
            "directory": None,
            "size_hint_mb": 0,
        },
        {
            "id": "clip-vit-base-patch32",
            "kind": "visual_embedding",
            "label": "CLIP ViT-B/32",
            "description": "Visual retrieval baseline nhẹ hơn cho hình, chart và page render.",
            "provider": "clip",
            "repo_id": "openai/clip-vit-base-patch32",
            "directory": "visual-clip",
            "size_hint_mb": 605,
        },
        {
            "id": "siglip-base-patch16-224",
            "kind": "visual_embedding",
            "label": "SigLIP Base 224",
            "description": "Visual-text embedding mạnh hơn cho profile ưu tiên chất lượng.",
            "provider": "siglip",
            "repo_id": "google/siglip-base-patch16-224",
            "directory": "visual-siglip-base",
            "size_hint_mb": 850,
        },
        {
            "id": "vlm-disabled",
            "kind": "multimodal_reasoner",
            "label": "VLM Off",
            "description": "Không nạp VLM để giữ mức dùng RAM/VRAM thấp nhất.",
            "provider": "none",
            "repo_id": None,
            "directory": None,
            "size_hint_mb": 0,
        },
        {
            "id": "smolvlm2-500m-video-instruct",
            "kind": "multimodal_reasoner",
            "label": "SmolVLM2 500M Video Instruct",
            "description": "VLM rất nhẹ để giữ suy luận hình ảnh trên laptop RAM/VRAM thấp.",
            "provider": "transformers",
            "repo_id": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
            "directory": "vlm-smolvlm2-500m",
            "size_hint_mb": 1100,
        },
        {
            "id": "smolvlm2-2.2b-instruct",
            "kind": "multimodal_reasoner",
            "label": "SmolVLM2 2.2B Instruct",
            "description": "VLM gọn cho hỏi đáp hình, bảng và biểu đồ với tài nguyên vừa phải.",
            "provider": "transformers",
            "repo_id": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
            "directory": "vlm-smolvlm2-2.2b",
            "size_hint_mb": 4500,
        },
        {
            "id": "qwen2.5-vl-3b-instruct",
            "kind": "multimodal_reasoner",
            "label": "Qwen2.5-VL 3B Instruct",
            "description": "VLM mạnh hơn cho suy luận chart, bảng và nội dung đa phương thức.",
            "provider": "transformers",
            "repo_id": "Qwen/Qwen2.5-VL-3B-Instruct",
            "directory": "vlm-qwen2.5-vl-3b",
            "size_hint_mb": 6500,
        },
    )

    PROFILES = (
        {
            "id": "lite",
            "label": "Lite",
            "description": "Cho laptop RAM thấp hoặc GPU 4 GB trở xuống.",
            "embedding": "hashing-lite",
            "reranker": "heuristic-reranker",
            "visual": "visual-disabled",
            "vlm": "vlm-disabled",
        },
        {
            "id": "lite-vision",
            "label": "Lite Vision",
            "description": "Cho laptop 8 GB RAM / GPU 4 GB: retrieval nhẹ nhưng vẫn có VLM local.",
            "embedding": "hashing-lite",
            "reranker": "heuristic-reranker",
            "visual": "visual-disabled",
            "vlm": "smolvlm2-500m-video-instruct",
        },
        {
            "id": "balanced",
            "label": "Balanced",
            "description": "Cân bằng chất lượng và tốc độ cho máy tầm trung.",
            "embedding": "multilingual-e5-small",
            "reranker": "mmarco-minilm-reranker",
            "visual": "clip-vit-base-patch32",
            "vlm": "smolvlm2-2.2b-instruct",
        },
        {
            "id": "quality",
            "label": "Quality",
            "description": "Ưu tiên chất lượng cho desktop nhiều RAM/VRAM.",
            "embedding": "multilingual-e5-base",
            "reranker": "mmarco-minilm-reranker",
            "visual": "siglip-base-patch16-224",
            "vlm": "qwen2.5-vl-3b-instruct",
        },
    )

    def __init__(
        self,
        model_root: str | Path,
        *,
        downloader: Callable[[str, Path], None] | None = None,
        hardware_probe: Callable[[], HardwareInfo] | None = None,
    ) -> None:
        self.model_root = Path(model_root)
        self.state_path = self.model_root / "manager-state.json"
        self._downloader = downloader or self._download_from_huggingface
        self._hardware_probe = hardware_probe or self.detect_hardware

    @staticmethod
    def detect_hardware() -> HardwareInfo:
        ram_bytes = 0
        if os.name == "nt":
            try:
                import ctypes

                class MemoryStatus(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                status = MemoryStatus()
                status.dwLength = ctypes.sizeof(MemoryStatus)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                    ram_bytes = int(status.ullTotalPhys)
            except Exception:
                ram_bytes = 0
        elif hasattr(os, "sysconf"):
            try:
                ram_bytes = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
            except (OSError, ValueError):
                ram_bytes = 0

        gpu_name = None
        vram_gb = None
        try:
            import torch

            if torch.cuda.is_available():
                properties = torch.cuda.get_device_properties(0)
                gpu_name = properties.name
                vram_gb = round(properties.total_memory / (1024**3), 1)
        except Exception:
            pass

        return HardwareInfo(
            ram_gb=round(ram_bytes / (1024**3), 1) if ram_bytes else 0.0,
            cpu_threads=os.cpu_count() or 1,
            gpu_name=gpu_name,
            vram_gb=vram_gb,
        )

    @staticmethod
    def recommend_profile(hardware: HardwareInfo) -> str:
        if hardware.ram_gb and hardware.ram_gb <= 6:
            return "lite"
        if hardware.ram_gb and hardware.ram_gb <= 10:
            return "lite-vision"
        if hardware.vram_gb is not None and hardware.vram_gb <= 4:
            return "lite-vision"
        if hardware.ram_gb >= 24 and (hardware.vram_gb or 0) >= 8:
            return "quality"
        return "balanced"

    def _model_definition(self, model_id: str) -> dict:
        model = next((item for item in self.MODELS if item["id"] == model_id), None)
        if model is None:
            raise KeyError(model_id)
        return dict(model)

    def _profile_definition(self, profile_id: str) -> dict:
        profile = next((item for item in self.PROFILES if item["id"] == profile_id), None)
        if profile is None:
            raise UnknownProfileError(f"Unknown model profile: {profile_id}")
        return dict(profile)

    def _model_path(self, model: dict) -> Path | None:
        directory = model.get("directory")
        return self.model_root / directory if directory else None

    def _is_installed(self, model: dict) -> bool:
        if model.get("repo_id") is None:
            return True
        path = self._model_path(model)
        return bool(path and path.is_dir() and any(path.iterdir()))

    def catalog(self) -> list[dict]:
        result = []
        for definition in self.MODELS:
            model = dict(definition)
            model["installed"] = self._is_installed(model)
            path = self._model_path(model)
            model["local_path"] = str(path) if path is not None else None
            result.append(model)
        return result

    def profile(self, profile_id: str) -> dict:
        profile = self._profile_definition(profile_id)
        embedding = self._model_definition(profile["embedding"])
        reranker = self._model_definition(profile["reranker"])
        visual = self._model_definition(profile["visual"])
        vlm = self._model_definition(profile["vlm"])
        missing = [
            model["id"]
            for model in (embedding, reranker, visual, vlm)
            if not self._is_installed(model)
        ]
        return {
            **profile,
            "installed": not missing,
            "missing_model_ids": missing,
            "download_size_mb": sum(
                int(model.get("size_hint_mb", 0))
                for model in (embedding, reranker, visual, vlm)
                if model["id"] in missing
            ),
        }

    def profiles(self) -> list[dict]:
        return [self.profile(profile["id"]) for profile in self.PROFILES]

    def _read_state(self) -> dict:
        if not self.state_path.exists():
            return {}
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _write_state(self, state: dict) -> None:
        self.model_root.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.state_path)

    def status(self) -> dict:
        hardware = self._hardware_probe()
        return {
            "hardware": asdict(hardware),
            "recommended_profile": self.recommend_profile(hardware),
            "active_profile": self._read_state().get("active_profile"),
            "profiles": self.profiles(),
            "catalog": self.catalog(),
        }

    def active_profile_id(self) -> str | None:
        value = self._read_state().get("active_profile")
        return str(value) if value else None

    def _runtime_model(self, model_id: str) -> dict:
        model = self._model_definition(model_id)
        path = self._model_path(model)
        return {
            "id": model["id"],
            "provider": model["provider"],
            "model_path": str(path) if path is not None else None,
        }

    def resolve(self, profile_id: str) -> dict:
        profile = self.profile(profile_id)
        if profile["missing_model_ids"]:
            raise ModelNotInstalledError(profile_id, profile["missing_model_ids"])
        return {
            **profile,
            "embedding": self._runtime_model(profile["embedding"]),
            "reranker": self._runtime_model(profile["reranker"]),
            "visual": self._runtime_model(profile["visual"]),
            "vlm": self._runtime_model(profile["vlm"]),
        }

    def activate(self, profile_id: str) -> dict:
        resolved = self.resolve(profile_id)
        self._write_state({"active_profile": profile_id})
        return resolved

    def download_profile(self, profile_id: str) -> dict:
        profile = self._profile_definition(profile_id)
        downloaded = []
        for model_id in (
            profile["embedding"],
            profile["reranker"],
            profile["visual"],
            profile["vlm"],
        ):
            model = self._model_definition(model_id)
            if self._is_installed(model):
                continue
            destination = self._model_path(model)
            repo_id = model.get("repo_id")
            if destination is None or repo_id is None:
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            self._downloader(repo_id, destination)
            if not self._is_installed(model):
                raise RuntimeError(f"Model download did not create files for {model_id}")
            downloaded.append(model_id)
        return {"profile_id": profile_id, "downloaded": downloaded, "profile": self.profile(profile_id)}

    @staticmethod
    def _download_from_huggingface(repo_id: str, destination: Path) -> None:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError(
                "Thiếu huggingface_hub. Cài nhóm dependency ML trước khi tải model."
            ) from exc
        snapshot_download(repo_id=repo_id, local_dir=str(destination))
