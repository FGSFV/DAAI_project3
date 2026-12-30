from __future__ import annotations
import pickle
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def _sample_queries(points: np.ndarray, occluded: np.ndarray, mode: str = "first", stride: int = 5):
    """
    points:   [N, T, 2] in pixel (x, y)
    occluded: [N, T] bool (True = occluso, False = visibile)
    Ritorna queries_xyt [Q, 3] (x, y, t) e query_track_idx [Q].
    """
    n_tracks, n_frames, _ = points.shape
    queries = []
    track_ids = []

    if mode == "first":
        for i in range(n_tracks):
            vis_idx = np.where(~occluded[i])[0]
            if len(vis_idx) == 0:
                continue
            t = int(vis_idx[0])
            x, y = points[i, t]
            queries.append([x, y, t])
            track_ids.append(i)
    elif mode == "strided":
        for i in range(n_tracks):
            for t in range(0, n_frames, stride):
                if not occluded[i, t]:
                    x, y = points[i, t]
                    queries.append([x, y, t])
                    track_ids.append(i)
    else:
        raise ValueError(f"query_mode non valido: {mode!r} (usa 'first' o 'strided')")

    return np.array(queries, dtype=np.float32), np.array(track_ids, dtype=np.int64)


class TapVidDavisDataset(Dataset):
    """
    Ogni elemento è un dict:
      - name:       str (es. 'bike-packing')
      - video:      torch.FloatTensor [T, 3, H, W] in [0, 1]
      - points:     np.ndarray [N, T, 2] coordinate (x, y) in pixel
      - occluded:   np.ndarray [N, T] bool (True = occluso)
      - visible:    np.ndarray [N, T] bool (True = visibile)
      - queries:    np.ndarray [Q, 3] (x, y, t)
      - track_ids:  np.ndarray [Q] indice della traccia corrispondente
    """

    def __init__(
        self,
        pkl_path: str = "dataset/tapvid_davis/tapvid_davis.pkl",
        eval_size: tuple[int, int] | None = (256, 256),  # (H, W) oppure None per tenere la risoluzione originale
        query_mode: str = "first",
        stride: int = 5,
    ):
        with open(pkl_path, "rb") as f:
            raw = pickle.load(f)

        self.video_names = sorted(raw.keys())
        self.raw = raw
        self.eval_size = eval_size
        self.query_mode = query_mode
        self.stride = stride

    def __len__(self) -> int:
        return len(self.video_names)

    def __getitem__(self, idx: int) -> dict:
        name = self.video_names[idx]
        item = self.raw[name]

        video = item["video"]  # [T, H, W, 3] uint8
        points = item["points"].astype(np.float32).copy()  # [N, T, 2]
        occluded = item["occluded"].astype(bool).copy()    # [N, T]

        t_len, orig_h, orig_w, _ = video.shape

        # Nel file ufficiale tapvid_davis.pkl le coordinate sono normalizzate in [0, 1]
        is_normalized = np.nanmax(points) <= 1.01
        if is_normalized:
            points[..., 0] *= orig_w
            points[..., 1] *= orig_h

        # Ridimensionamento opzionale (256x256 è lo standard di valutazione TAP-Vid)
        if self.eval_size is not None:
            target_h, target_w = self.eval_size
            if (orig_h, orig_w) != (target_h, target_w):
                resized = [
                    cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                    for frame in video
                ]
                video = np.stack(resized, axis=0)
                points[..., 0] *= (target_w / orig_w)
                points[..., 1] *= (target_h / orig_h)

        visible = ~occluded
        queries, track_ids = _sample_queries(points, occluded, mode=self.query_mode, stride=self.stride)

        video_tensor = torch.from_numpy(video).permute(0, 3, 1, 2).float() / 255.0  # [T, 3, H, W]

        return {
            "name": name,
            "video": video_tensor,
            "points": points,
            "occluded": occluded,
            "visible": visible,
            "queries": queries,
            "track_ids": track_ids,
        }


if __name__ == "__main__":
    ds = TapVidDavisDataset()
    print(f"Trovati {len(ds)} video in TAP-Vid-DAVIS.")
    sample = ds[0]
    print("Esempio:", sample["name"])
    print("  video:   ", tuple(sample["video"].shape))
    print("  points:  ", sample["points"].shape)
    print("  occluded:", sample["occluded"].shape)
    print("  queries: ", sample["queries"].shape)