from __future__ import annotations

import os
import glob
from typing import Optional
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def _pick_key(data_dict: dict, candidates: list[str], required: bool = True):
    for key in candidates:
        if key in data_dict:
            return data_dict[key]
    if required:
        raise KeyError(
            f"Nessuna chiave trovata tra {candidates}. Chiavi disponibili: {list(data_dict.keys())}"
        )
    return None


def _decode_jpeg_bytes(jpeg_list) -> np.ndarray:
    frames = []
    for raw in jpeg_list:
        arr = np.frombuffer(bytes(raw), dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Impossibile decodificare un frame JPEG da images_jpeg_bytes.")
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return np.stack(frames, axis=0)  # [T, H, W, 3] uint8


def project_3d_to_2d(tracks_xyz: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    """
    Proietta punti 3D [T, Q, 3] sul piano immagine [T, Q, 2] usando modello pinhole.
    intrinsics: [fx, fy, cx, cy] oppure matrice 3x3.
    """
    intr = np.asarray(intrinsics, dtype=np.float32)
    if intr.shape == (3, 3):
        fx, fy, cx, cy = intr[0, 0], intr[1, 1], intr[0, 2], intr[1, 2]
    else:
        fx, fy, cx, cy = intr[:4]

    x = tracks_xyz[..., 0]
    y = tracks_xyz[..., 1]
    z = np.where(np.abs(tracks_xyz[..., 2]) < 1e-6, 1e-6, tracks_xyz[..., 2])
    u = fx * (x / z) + cx
    v = fy * (y / z) + cy
    return np.stack([u, v], axis=-1)


class TapVid3DDataset(Dataset):
    """
    Cerca tutti i file .npz e .npy dentro root_dir (anche nelle sottocartelle adt/, drivetrack/, pstudio/).
    """

    def __init__(self, root_dir: str = "dataset/tapvid3d_minival"):
        self.root_dir = root_dir
        patterns = [
            os.path.join(root_dir, "**", "*.npz"),
            os.path.join(root_dir, "**", "*.npy"),
        ]
        files = []
        for pat in patterns:
            files.extend(glob.glob(pat, recursive=True))
        self.files = sorted(files)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict:
        path = self.files[idx]
        rel = os.path.relpath(path, self.root_dir)
        parts = rel.split(os.sep)
        subset = parts[0] if len(parts) > 1 else "unknown"
        name = os.path.splitext(os.path.basename(path))[0]

        loaded = np.load(path, allow_pickle=True)
        if hasattr(loaded, "files"):
            d = {k: loaded[k] for k in loaded.files}
        else:
            d = loaded.item()

        tracks_xyz = _pick_key(d, ["tracks_XYZ", "tracks_xyz"]).astype(np.float32)  # [T, Q, 3]
        queries_xyt = _pick_key(d, ["queries_xyt", "query_xyt"]).astype(np.float32)  # [Q, 3]
        visibility = _pick_key(d, ["visibility"]).astype(bool)  # [Q, T] o [T, Q]
        intrinsics = _pick_key(d, ["fx_fy_cx_cy", "camera_intrinsics"]).astype(np.float32)

        # Normalizziamo la shape di visibility a [T, Q] per allinearla a tracks_xyz [T, Q, 3]
        t_len, q_len, _ = tracks_xyz.shape
        if visibility.shape == (q_len, t_len):
            visibility = visibility.T
        elif visibility.shape != (t_len, q_len):
            raise ValueError(f"Shape visibility inattesa: {visibility.shape} (attesa {(t_len, q_len)} o {(q_len, t_len)})")

        # Carichiamo i frame video se inclusi nel file .npz
        jpeg_bytes = _pick_key(d, ["images_jpeg_bytes"], required=False)
        video_raw = _pick_key(d, ["video", "images"], required=False)

        video_tensor: Optional[torch.Tensor] = None
        if jpeg_bytes is not None:
            video_np = _decode_jpeg_bytes(jpeg_bytes)
            video_tensor = torch.from_numpy(video_np).permute(0, 3, 1, 2).float() / 255.0
        elif video_raw is not None:
            video_np = np.asarray(video_raw)
            if video_np.dtype != np.float32:
                video_np = video_np.astype(np.float32) / 255.0
            video_tensor = torch.from_numpy(video_np).permute(0, 3, 1, 2)

        points_2d = project_3d_to_2d(tracks_xyz, intrinsics)

        return {
            "name": name,
            "subset": subset,
            "path": path,
            "video": video_tensor,       # [T, 3, H, W] o None
            "tracks_xyz": tracks_xyz,    # [T, Q, 3] in metri
            "points_2d": points_2d,      # [T, Q, 2] riproiezione GT in pixel
            "queries_xyt": queries_xyt,  # [Q, 3]
            "visibility": visibility,    # [T, Q] bool
            "intrinsics": intrinsics,    # [fx, fy, cx, cy] o 3x3
        }