from __future__ import annotations

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F


def _add_opend4rt_to_path(repo_dir: str) -> str:
    abs_repo = os.path.abspath(repo_dir)
    if not os.path.isdir(abs_repo):
        raise FileNotFoundError(f"Cartella Open-d4rt non trovata: {abs_repo}")
    if abs_repo not in sys.path:
        sys.path.insert(0, abs_repo)
    return abs_repo


def _unwrap_state_dict(payload) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("state_dict", "model", "module", "network", "net"):
            val = payload.get(key)
            if isinstance(val, dict):
                return val
        if payload and all(torch.is_tensor(v) for v in payload.values()):
            return payload
    return {}


class OpenD4RTTracker:
    """
    Wrapper attorno a Lijiaxin0111/Open-d4rt, pensato per GPU da 4-6 GB (RTX 3050 laptop).
    Richiede ..\Open-d4rt clonato e il checkpoint OpenD4RT_32CLIP_9Dataset_NoAUG scaricato.
    """

    def __init__(
        self,
        repo_dir: str = r"..\Open-d4rt",
        exp_dir: str = r"..\Open-d4rt\checkpoints\OpenD4RT_32CLIP_9Dataset_NoAUG",
        image_hw: tuple[int, int] = (256, 256),
        query_chunk_size: int = 1024,
        device: str | None = None,
    ):
        self.repo_dir = _add_opend4rt_to_path(repo_dir)
        self.image_hw = image_hw
        self.query_chunk_size = query_chunk_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        from src.core import load_checkpoint, load_yaml_config
        from src.model import build_model
        from src.eval.tasks import _encode_model_memory
        from infer_track_3d import _run_clip_queries_for_target_indices

        self._encode_model_memory = _encode_model_memory
        self._run_clip_queries_for_target_indices = _run_clip_queries_for_target_indices

        cfg_path = os.path.join(exp_dir, "model.yaml")
        ckpt_path = os.path.join(exp_dir, "opend4rt.ckpt")
        if not os.path.exists(cfg_path) or not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"Checkpoint OpenD4RT non trovato in {os.path.abspath(exp_dir)}. "
                "Controlla che esistano model.yaml e opend4rt.ckpt."
            )

        cfg = load_yaml_config(cfg_path)
        self.model = build_model(cfg["model"]).eval()
        payload = load_checkpoint(ckpt_path, map_location="cpu")
        state_dict = _unwrap_state_dict(payload)
        if not state_dict:
            raise RuntimeError(f"Nessun peso trovato in {ckpt_path}")
        res = self.model.load_state_dict(state_dict, strict=False)
        print(
            f"Caricato OpenD4RT su {self.device} "
            f"(missing={len(res.missing_keys)}, unexpected={len(res.unexpected_keys)})"
        )
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def track(
        self,
        video: torch.Tensor,
        query_points_xy: np.ndarray,
        vis_threshold: float = 0.5,
    ) -> dict[str, np.ndarray]:
        """
        video:           torch.FloatTensor [T, 3, H, W] in [0, 1]
        query_points_xy: np.ndarray [N, 2] coordinate (x, y) SUL FRAME 0 alla risoluzione (W, H) di `video`

        Ritorna dict con:
          - tracks_xyz:    [N, T, 3] coordinate 3D in sistema camera locale
          - tracks_uv_px:  [N, T, 2] coordinate 2D in pixel alla risoluzione (W, H) di `video`
          - pred_occluded: [N, T] bool (True = occluso)
          - vis_scores:    [N, T] float in [0, 1]
        """
        t_len, _, orig_h, orig_w = video.shape
        target_h, target_w = self.image_hw

        frames = F.interpolate(video, size=(target_h, target_w), mode="bilinear", align_corners=False)
        video_clip = frames.to(self.device, non_blocking=True).unsqueeze(0)  # [1, T, 3, H, W]
        aspect_tensor = torch.tensor([float(orig_w) / max(1.0, float(orig_h))], dtype=torch.float32, device=self.device)

        q_uv_norm = np.asarray(query_points_xy, dtype=np.float32).copy()
        q_uv_norm[:, 0] = np.clip(q_uv_norm[:, 0] / max(1.0, float(orig_w)), 0.0, 1.0)
        q_uv_norm[:, 1] = np.clip(q_uv_norm[:, 1] / max(1.0, float(orig_h)), 0.0, 1.0)

        n_q = q_uv_norm.shape[0]
        q_src = np.zeros((n_q,), dtype=np.int64)
        local_tgt = np.arange(t_len, dtype=np.int64)

        memory = self._encode_model_memory(model=self.model, video_b=video_clip, aspect_b=aspect_tensor)
        pred_local, _ = self._run_clip_queries_for_target_indices(
            model=self.model,
            video_clip=video_clip,
            aspect_ratio=aspect_tensor,
            memory=memory,
            query_uv_norm=q_uv_norm,
            query_src_indices=q_src,
            local_target_indices=local_tgt,
            query_chunk_size=self.query_chunk_size,
        )

        tracks_xyz = pred_local["xyz_3d"].astype(np.float32)        # [N, T, 3]
        uv_norm = pred_local["uv_2d"].astype(np.float32)            # [N, T, 2] in [0, 1]
        vis_logits = pred_local["visibility"].astype(np.float32)    # [N, T]
        vis_scores = 1.0 / (1.0 + np.exp(-np.clip(vis_logits, -30.0, 30.0)))
        pred_occluded = vis_scores < vis_threshold

        tracks_uv_px = uv_norm.copy()
        tracks_uv_px[..., 0] *= float(orig_w)
        tracks_uv_px[..., 1] *= float(orig_h)

        if self.device == "cuda":
            torch.cuda.empty_cache()

        return {
            "tracks_xyz": tracks_xyz,
            "tracks_uv_px": tracks_uv_px,
            "pred_occluded": pred_occluded,
            "vis_scores": vis_scores,
        }