from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class VGGTTracker:
    """
    Wrapper leggero attorno a facebookresearch/vggt pensato per GPU da 4-6 GB (es. RTX 3050 laptop).
    Richiede: git clone https://github.com/facebookresearch/vggt.git ..\vggt
              e pip install -e ..\vggt (o PYTHONPATH verso ..\vggt).
    """

    def __init__(self, model_name: str = "facebook/VGGT-1B", input_size: int = 252, device: str | None = None):
        if input_size % 14 != 0:
            raise ValueError("input_size deve essere multiplo di 14 per VGGT (es. 224, 252, 280, 336).")

        from vggt.models.vggt import VGGT

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.input_size = input_size

        if self.device == "cuda":
            major = torch.cuda.get_device_capability()[0]
            self.dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            self.dtype = torch.float32

        print(f"Caricamento {model_name} su {self.device} (dtype={self.dtype}, res={input_size}x{input_size})...")
        self.model = VGGT.from_pretrained(model_name).to(self.device).eval()

    @torch.inference_mode()
    def track_2d(
        self,
        video: torch.Tensor,
        query_points_xy: np.ndarray,
        vis_threshold: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        video:           torch.FloatTensor [T, 3, H, W] in [0, 1]
        query_points_xy: np.ndarray [N, 2] coordinate (x, y) SUL FRAME 0 alla risoluzione (W, H) di `video`

        Ritorna:
          pred_points:   [N, T, 2] alla risoluzione originale (W, H) di `video`
          pred_occluded: [N, T] bool (True = occluso)
          vis_scores:    [N, T] float in [0, 1]
        """
        t_len, _, orig_h, orig_w = video.shape
        size = self.input_size

        # Ridimensiona a (size, size) per entrare comodamente nei 4-6 GB di VRAM
        frames = F.interpolate(video, size=(size, size), mode="bilinear", align_corners=False)
        frames = frames.to(self.device, non_blocking=True).unsqueeze(0)  # [1, T, 3, S, S]

        q_pts = torch.as_tensor(query_points_xy, dtype=torch.float32, device=self.device).clone()
        q_pts[:, 0] *= size / orig_w
        q_pts[:, 1] *= size / orig_h
        q_pts = q_pts.unsqueeze(0)  # [1, N, 2]

        amp_ctx = (
            torch.amp.autocast("cuda", dtype=self.dtype)
            if self.device == "cuda"
            else torch.no_grad()
        )
        with amp_ctx:
            aggregated_tokens_list, ps_idx = self.model.aggregator(frames)
            track_list, vis_score, conf_score = self.model.track_head(
                aggregated_tokens_list,
                frames,
                ps_idx,
                query_points=q_pts,
            )

        # track_list[-1] ha shape [1, T, N, 2], vis_score ha shape [1, T, N]
        tracks = track_list[-1][0].float().cpu().numpy()   # [T, N, 2]
        vis = vis_score[0].float().cpu().numpy()           # [T, N]

        # Se i logit non sono ancora in [0, 1], applichiamo la sigmoide
        if vis.min() < -0.01 or vis.max() > 1.01:
            vis = 1.0 / (1.0 + np.exp(-vis))

        # Riportiamo alla risoluzione (orig_w, orig_h) e trasponiamo a [N, T, ...]
        tracks[..., 0] *= orig_w / size
        tracks[..., 1] *= orig_h / size

        pred_points = np.transpose(tracks, (1, 0, 2))  # [N, T, 2]
        vis_scores = np.transpose(vis, (1, 0))         # [N, T]
        pred_occluded = vis_scores < vis_threshold

        if self.device == "cuda":
            torch.cuda.empty_cache()

        return pred_points, pred_occluded, vis_scores