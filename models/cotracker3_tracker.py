"""Wrapper CoTracker3 (facebookresearch/co-tracker) compatibile con RTX 3050 4 GB VRAM.

Convenzioni:
- frames_rgb: np.ndarray [T, H, W, 3] uint8 (RGB)
- queries_txy: np.ndarray [N, 3] float32 (t_q, x_px, y_px)
- output: (pred_tracks [N, T, 2] float32 pixel (x, y), pred_visible [N, T] bool)
"""

from __future__ import annotations

import gc
from typing import Tuple

import numpy as np
import torch


class CoTracker3Wrapper:
    def __init__(
        self,
        mode: str = "offline",
        device: str = "cuda",
        backward_tracking: bool = True,
    ) -> None:
        if mode not in ("offline", "online"):
            raise ValueError("mode deve essere 'offline' oppure 'online'.")
        self.mode = mode
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.backward_tracking = backward_tracking
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        hub_name = "cotracker3_offline" if self.mode == "offline" else "cotracker3_online"
        print(f"Caricamento {hub_name} su {self.device}...")
        model = torch.hub.load("facebookresearch/co-tracker", hub_name)
        model.eval().to(self.device)
        self._model = model

    @torch.inference_mode()
    def track(
        self,
        frames_rgb: np.ndarray,
        queries_txy: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        self._load()
        assert self._model is not None

        # CoTracker3 vuole video [B, T, 3, H, W] in float32 range [0, 255]
        video = torch.from_numpy(frames_rgb).permute(0, 3, 1, 2)[None].float().to(self.device)
        queries = torch.from_numpy(queries_txy.astype(np.float32))[None].to(self.device)

        use_amp = self.device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        if self.mode == "offline":
            with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                pred_tracks, pred_visibility = self._model(
                    video,
                    queries=queries,
                    backward_tracking=self.backward_tracking,
                )
        else:
            # Modalita online: minore picco di VRAM su clip lunghe
            step = self._model.step
            with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                self._model(video_chunk=video, is_first_step=True, queries=queries)
                for ind in range(0, video.shape[1] - step, step):
                    pred_tracks, pred_visibility = self._model(
                        video_chunk=video[:, ind : ind + step * 2]
                    )

        tracks_np = pred_tracks[0].permute(1, 0, 2).float().cpu().numpy()   # [N, T, 2]
        vis_np = pred_visibility[0].permute(1, 0).bool().cpu().numpy()      # [N, T]
        return tracks_np, vis_np

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
