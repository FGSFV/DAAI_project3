"""Stima e caching delle mappe di profondita D_t [T, H, W] per il lifting 2D -> 3D (Sezione 3.4).

Supporta due sorgenti selezionabili da CLI (--depth-source):
1. depth_anything (default): utilizza Depth Anything (Hugging Face Transformers),
   default 'depth-anything/Depth-Anything-V2-Small-hf' (pubblico, leggero, 4 GB VRAM safe).
   Puo essere sostituito con qualsiasi checkpoint compatibile Depth Anything 3 passando --depth-model.
2. vggt_depth: tenta di estrarre la depth map interna da facebook/VGGT-1B (aggregator + depth_head)
   se il repo esterno 'vggt' e installato.

Nota metrica:
- La depth di Depth Anything V2 e relativa (inversa/disparity-like): la convertiamo in
  profondita positiva relativa z = 1 / (d + eps) e le metriche ufficiali TAPVid-3D
  (global_median / per_trajectory) risolvono la scala rispetto al GT.
- Salva le mappe in float16 dentro outputs/cache_depth/ per riutilizzarle su tutti i metodi 3D.
"""

from __future__ import annotations

import gc
import re
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

DEFAULT_DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
DEFAULT_DEPTH_CACHE = Path("outputs/cache_depth")


def _safe_slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", text).strip("_")


def _select_dtype(device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


class DepthEstimator:
    """Wrapper lazy con cache float16 su disco per rientrare in 4 GB VRAM."""

    def __init__(
        self,
        source: str = "depth_anything",
        model_name: str = DEFAULT_DEPTH_MODEL,
        device: str = "cuda",
        cache_dir: Path = DEFAULT_DEPTH_CACHE,
        vggt_input_size: int = 252,
    ) -> None:
        if source not in ("depth_anything", "vggt_depth"):
            raise ValueError("source deve essere 'depth_anything' oppure 'vggt_depth'.")
        self.source = source
        self.model_name = model_name
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.vggt_input_size = int(vggt_input_size)
        self._model = None
        self._processor = None

    def cache_path(self, clip_name: str, num_frames: int, h: int, w: int) -> Path:
        tag = f"{self.source}_{_safe_slug(self.model_name)}"
        return self.cache_dir / f"{_safe_slug(clip_name)}_T{num_frames}_{h}x{w}_{tag}.npy"

    def _load_depth_anything(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        print(f"Caricamento depth model '{self.model_name}' su {self.device}...")
        self._processor = AutoImageProcessor.from_pretrained(self.model_name)
        dtype = _select_dtype(self.device)
        self._model = AutoModelForDepthEstimation.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
        ).eval().to(self.device)

    def _load_vggt(self) -> None:
        if self._model is not None:
            return
        try:
            from vggt.models.vggt import VGGT
        except Exception as exc:
            raise RuntimeError(
                "Per --depth-source vggt_depth serve il pacchetto 'vggt' (repo facebookresearch/vggt). "
                "In alternativa usa --depth-source depth_anything (default pubblico e leggero)."
            ) from exc

        print(f"Caricamento facebook/VGGT-1B per depth interna (res={self.vggt_input_size})...")
        self._model = VGGT.from_pretrained("facebook/VGGT-1B").eval().to(self.device)

    @torch.inference_mode()
    def predict_clip(
        self,
        clip_name: str,
        frames_rgb: np.ndarray,
        force_recompute: bool = False,
    ) -> np.ndarray:
        """Restituisce depth relativa positiva [T, H, W] float32 (riallineata alla size dei frame)."""
        t_len, h, w, _ = frames_rgb.shape
        cpath = self.cache_path(clip_name, t_len, h, w)
        if cpath.exists() and not force_recompute:
            cached = np.load(cpath)
            if cached.shape == (t_len, h, w):
                return cached.astype(np.float32)

        if self.source == "depth_anything":
            depths = self._infer_depth_anything(frames_rgb)
        else:
            depths = self._infer_vggt_depth(frames_rgb)

        # Pulizia valori non finiti e floor positivo
        depths = np.nan_to_num(depths, nan=1.0, posinf=10.0, neginf=0.05)
        depths = np.clip(depths, 1e-3, 1e4).astype(np.float32)

        np.save(cpath, depths.astype(np.float16))
        return depths

    def _infer_depth_anything(self, frames_rgb: np.ndarray) -> np.ndarray:
        self._load_depth_anything()
        assert self._model is not None and self._processor is not None

        t_len, h, w, _ = frames_rgb.shape
        dtype = _select_dtype(self.device)
        out_depths = np.zeros((t_len, h, w), dtype=np.float32)

        # Frame-by-frame per tenere la VRAM bassissima su RTX 3050 4 GB
        for t in range(t_len):
            inputs = self._processor(images=frames_rgb[t], return_tensors="pt")
            inputs = {k: v.to(self.device, dtype=dtype if v.is_floating_point() else v.dtype) for k, v in inputs.items()}
            with torch.autocast(
                device_type=self.device.type,
                dtype=dtype,
                enabled=(self.device.type == "cuda"),
            ):
                pred = self._model(**inputs).predicted_depth

            pred_up = torch.nn.functional.interpolate(
                pred.unsqueeze(1).float(),
                size=(h, w),
                mode="bicubic",
                align_corners=False,
            ).squeeze(0).squeeze(0)
            arr = pred_up.cpu().numpy()

            # Depth Anything V2 predice profondita inversa/relativa: conversione stabile in z > 0
            arr = np.maximum(arr, 0.0)
            p_hi = float(np.percentile(arr, 99.5)) if arr.size > 0 else 1.0
            if p_hi > 1e-6:
                disp = np.clip(arr / p_hi, 0.0, 1.0)
                z = 1.0 / (disp + 0.05)
            else:
                z = np.ones((h, w), dtype=np.float32)
            out_depths[t] = z

        return out_depths

    def _infer_vggt_depth(self, frames_rgb: np.ndarray) -> np.ndarray:
        self._load_vggt()
        assert self._model is not None

        t_len, h, w, _ = frames_rgb.shape
        s = self.vggt_input_size
        resized = np.stack([cv2.resize(f, (s, s), interpolation=cv2.INTER_AREA) for f in frames_rgb], axis=0)
        imgs = torch.from_numpy(resized).permute(0, 3, 1, 2).float() / 255.0
        imgs = imgs.to(self.device)  # [T, 3, S, S]

        dtype = _select_dtype(self.device)
        with torch.autocast(device_type=self.device.type, dtype=dtype, enabled=(self.device.type == "cuda")):
            agg_tokens, patch_start_idx = self._model.aggregator(imgs.unsqueeze(0))
            if not hasattr(self._model, "depth_head"):
                raise RuntimeError("Il modello VGGT caricato non espone 'depth_head'.")
            depth_out = self._model.depth_head(agg_tokens, imgs.unsqueeze(0), patch_start_idx)

        depth_tensor = depth_out[0] if isinstance(depth_out, (tuple, list)) else depth_out
        # Gestisce shape [B, T, S, S, 1] oppure [B, T, S, S]
        depth_tensor = depth_tensor.squeeze(0).squeeze(-1).float().cpu().numpy()

        out_depths = np.zeros((t_len, h, w), dtype=np.float32)
        for t in range(t_len):
            out_depths[t] = cv2.resize(depth_tensor[t], (w, h), interpolation=cv2.INTER_LINEAR)
        return out_depths

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        if self._processor is not None:
            del self._processor
            self._processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
