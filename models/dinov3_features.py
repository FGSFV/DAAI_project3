"""Estrazione e caching delle feature dense DINOv3 (riutilizzate da 4 baseline 2D).

Ottimizzato per RTX 3050 Laptop (4 GB VRAM):
- Processa i frame in micro-batch configurabili con AMP (bfloat16 / float16).
- Salva i tensori normalizzati L2 [T, C, H', W'] in float16 su disco.
- Supporta sia HuggingFace Transformers (default: facebook/dinov3-vits16-pretrain-lvd1689m)
  sia modelli compatibili (es. facebook/dinov2-small) per test rapidi se il repo gated
  DINOv3 non ha ancora HF_TOKEN configurato.
"""

from __future__ import annotations

import gc
import math
import os
import re
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_DINOV3_MODEL = "facebook/dinov3-vits16-pretrain-lvd1689m"
DEFAULT_CACHE_DIR = Path("outputs/cache_dinov3")


def _safe_slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", text).strip("_")


def _select_dtype(device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _extract_patch_tokens(
    model: torch.nn.Module,
    pixel_values: torch.Tensor,
    input_hw: Tuple[int, int],
) -> torch.Tensor:
    """Restituisce la mappa patch [B, C, H', W'] gestendo CLS e register tokens."""
    outputs = model(pixel_values=pixel_values)

    if hasattr(outputs, "last_hidden_state"):
        tokens = outputs.last_hidden_state
    elif isinstance(outputs, (tuple, list)):
        tokens = outputs[0]
    else:
        raise RuntimeError("Output del backbone non riconosciuto.")

    # Stima numero di patch attese a partire da patch_size del config
    patch_size = getattr(getattr(model, "config", None), "patch_size", 16)
    if isinstance(patch_size, (tuple, list)):
        ph, pw = int(patch_size[0]), int(patch_size[1])
    else:
        ph = pw = int(patch_size)

    hp = input_hw[0] // ph
    wp = input_hw[1] // pw
    expected_patches = hp * wp

    n_tokens = tokens.shape[1]
    if n_tokens < expected_patches:
        raise RuntimeError(
            f"Numero token insufficiente: {n_tokens} < {expected_patches} "
            f"(input={input_hw}, patch={ph}x{pw})."
        )

    # Rimuove token speciali in testa (1 CLS + eventuali N register tokens DINOv3)
    num_prefix = n_tokens - expected_patches
    patch_tokens = tokens[:, num_prefix:, :]  # [B, H'*W', C]
    b, _, c = patch_tokens.shape
    feat_map = patch_tokens.reshape(b, hp, wp, c).permute(0, 3, 1, 2).contiguous()
    return feat_map


def _resize_to_multiple(
    frames: np.ndarray,
    target_size: int,
    multiple: int = 16,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Ridimensiona tutti i frame [T, H, W, 3] a un lato multiplo di patch_size."""
    t, h, w, _ = frames.shape
    scale = float(target_size) / float(max(h, w))
    new_h = max(multiple, int(round((h * scale) / multiple)) * multiple)
    new_w = max(multiple, int(round((w * scale) / multiple)) * multiple)

    if new_h == h and new_w == w:
        return frames, (h, w)

    resized = np.stack(
        [cv2.resize(f, (new_w, new_h), interpolation=cv2.INTER_AREA) for f in frames],
        axis=0,
    )
    return resized, (new_h, new_w)


def _normalize_imagenet(batch_uint8: np.ndarray, mean: np.ndarray, std: np.ndarray) -> torch.Tensor:
    x = batch_uint8.astype(np.float32) / 255.0
    x = (x - mean[None, None, None, :]) / std[None, None, None, :]
    x = np.transpose(x, (0, 3, 1, 2))
    return torch.from_numpy(x)


class DINOv3FeatureExtractor:
    """Wrapper lazy: carica il modello solo se la cache disco non e presente."""

    def __init__(
        self,
        model_name: str = DEFAULT_DINOV3_MODEL,
        device: str = "cuda",
        input_size: int = 512,
        batch_size: int = 2,
        cache_dir: Path = DEFAULT_CACHE_DIR,
    ) -> None:
        self.model_name = model_name
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.input_size = int(input_size)
        self.batch_size = max(1, int(batch_size))
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model: Optional[torch.nn.Module] = None
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self._patch_size = 16

    def _load_model(self) -> None:
        if self._model is not None:
            return

        from transformers import AutoImageProcessor, AutoModel

        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        print(f"Caricamento backbone feature {self.model_name} su {self.device}...")
        try:
            processor = AutoImageProcessor.from_pretrained(self.model_name, token=hf_token)
            if hasattr(processor, "image_mean") and processor.image_mean is not None:
                self._mean = np.array(processor.image_mean, dtype=np.float32)
            if hasattr(processor, "image_std") and processor.image_std is not None:
                self._std = np.array(processor.image_std, dtype=np.float32)

            dtype = _select_dtype(self.device)
            model = AutoModel.from_pretrained(
                self.model_name,
                token=hf_token,
                torch_dtype=dtype,
            )
            ps = getattr(model.config, "patch_size", 16)
            self._patch_size = int(ps[0]) if isinstance(ps, (tuple, list)) else int(ps)
            model.eval().to(self.device)
            self._model = model
        except Exception as exc:
            raise RuntimeError(
                f"Impossibile caricare '{self.model_name}'. "
                "Per DINOv3 gated su Hugging Face imposta HF_TOKEN "
                "($env:HF_TOKEN='hf_...') dopo aver accettato la licenza, "
                "oppure passa un checkpoint locale / alternativo con --dinov3-model "
                "(es. facebook/dinov2-small per test pipeline).\n"
                f"Dettaglio: {exc}"
            ) from exc

    def cache_path(self, video_name: str, num_frames: int) -> Path:
        slug = _safe_slug(self.model_name)
        return self.cache_dir / f"{_safe_slug(video_name)}_T{num_frames}_S{self.input_size}_{slug}.pt"

    @torch.inference_mode()
    def extract(
        self,
        video_name: str,
        frames_rgb: np.ndarray,
        force_recompute: bool = False,
    ) -> torch.Tensor:
        """Estrae (o carica da cache) feature [T, C, H', W'] L2-normalizzate in float32 su CPU."""
        t = frames_rgb.shape[0]
        cpath = self.cache_path(video_name, t)
        if cpath.exists() and not force_recompute:
            cached = torch.load(cpath, map_location="cpu", weights_only=True)
            if isinstance(cached, torch.Tensor) and cached.shape[0] == t:
                return cached.float()

        self._load_model()
        assert self._model is not None

        resized, hw = _resize_to_multiple(frames_rgb, self.input_size, multiple=self._patch_size)
        dtype = _select_dtype(self.device)
        chunks = []

        for start in range(0, t, self.batch_size):
            batch_np = resized[start : start + self.batch_size]
            batch = _normalize_imagenet(batch_np, self._mean, self._std).to(self.device, dtype=dtype)
            with torch.autocast(
                device_type=self.device.type,
                dtype=dtype,
                enabled=(self.device.type == "cuda"),
            ):
                feat_map = _extract_patch_tokens(self._model, batch, hw)
            feat_map = F.normalize(feat_map.float(), p=2, dim=1)
            chunks.append(feat_map.cpu().half())

        all_feats = torch.cat(chunks, dim=0)  # [T, C, H', W'] float16 su CPU
        torch.save(all_feats, cpath)
        return all_feats.float()

    def unload(self) -> None:
        """Libera la VRAM prima di caricare CoTracker3 / VGGT / OpenD4RT."""
        if self._model is not None:
            del self._model
            self._model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def sample_descriptor(
    feat_map: torch.Tensor,
    x_px: float,
    y_px: float,
    img_hw: Tuple[int, int],
) -> torch.Tensor:
    """Campionamento bilineare del descrittore L2-normalizzato alle coordinate pixel (x, y)."""
    h_img, w_img = img_hw
    x_norm = (float(x_px) / max(w_img - 1, 1)) * 2.0 - 1.0
    y_norm = (float(y_px) / max(h_img - 1, 1)) * 2.0 - 1.0
    grid = torch.tensor([[[[x_norm, y_norm]]]], dtype=feat_map.dtype, device=feat_map.device)
    sampled = F.grid_sample(
        feat_map.unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    vec = sampled.reshape(-1)
    return F.normalize(vec, p=2, dim=0)


def cosine_similarity_map(
    descriptor: torch.Tensor,
    feat_map: torch.Tensor,
) -> np.ndarray:
    """Restituisce mappa di similarita coseno [H', W'] tra descrittore [C] e feat_map [C, H', W']."""
    d = F.normalize(descriptor, p=2, dim=0)
    sim = torch.einsum("c,chw->hw", d, feat_map)
    return sim.numpy()


def refine_peak_subpixel(
    score_map: np.ndarray,
    img_hw: Tuple[int, int],
    window: int = 1,
    temperature: float = 0.07,
) -> Tuple[float, float, float]:
    """Trova il picco (x_px, y_px, max_score) con media pesata softmax locale 3x3."""
    hp, wp = score_map.shape
    h_img, w_img = img_hw
    flat_idx = int(np.argmax(score_map))
    py, px = divmod(flat_idx, wp)
    peak_val = float(score_map[py, px])

    y0 = max(0, py - window)
    y1 = min(hp, py + window + 1)
    x0 = max(0, px - window)
    x1 = min(wp, px + window + 1)

    patch = score_map[y0:y1, x0:x1].astype(np.float64)
    logits = (patch - np.max(patch)) / max(temperature, 1e-4)
    weights = np.exp(logits)
    weights /= np.sum(weights) + 1e-12

    yy, xx = np.mgrid[y0:y1, x0:x1]
    ry = float(np.sum(weights * yy))
    rx = float(np.sum(weights * xx))

    # Mappa coordinate centro-cella della griglia patch -> pixel immagine originale
    x_px = ((rx + 0.5) / wp) * w_img - 0.5
    y_px = ((ry + 0.5) / hp) * h_img - 0.5
    x_px = float(np.clip(x_px, 0.0, w_img - 1))
    y_px = float(np.clip(y_px, 0.0, h_img - 1))
    return x_px, y_px, peak_val


def gaussian_prior_map(
    shape_hw: Tuple[int, int],
    pred_xy_px: Tuple[float, float],
    img_hw: Tuple[int, int],
    sigma_px: float,
) -> np.ndarray:
    """Genera un prior gaussiano in log-spazio [H', W'] centrato sulla predizione CV."""
    hp, wp = shape_hw
    h_img, w_img = img_hw
    xs = ((np.arange(wp, dtype=np.float32) + 0.5) / wp) * w_img - 0.5
    ys = ((np.arange(hp, dtype=np.float32) + 0.5) / hp) * h_img - 0.5
    xx, yy = np.meshgrid(xs, ys)
    dist2 = (xx - pred_xy_px[0]) ** 2 + (yy - pred_xy_px[1]) ** 2
    sigma = max(float(sigma_px), 1.0)
    return np.exp(-0.5 * dist2 / (sigma * sigma))


def estimate_feature_grid_size(feat_map: torch.Tensor) -> int:
    return int(math.sqrt(feat_map.shape[1] * feat_map.shape[2]))
