from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt
import torch

from data.tapvid_dataloader import TapVidDavisDataset
from models.vggt_tracker import VGGTTracker
from utils.metrics import compute_tapvid_2d_metrics


SELECTED_VIDEOS = [
    "parkour",
    "bmx-trees",
    "dance-twirl",
    "drift-straight",
    "motocross-jump",
    "libby",
    "blackswan",  # video facile di controllo
]


def save_q2_comparison(
    video_tensor: torch.Tensor,
    gt_pts: np.ndarray,
    gt_occ: np.ndarray,
    pred_pts: np.ndarray,
    pred_occ: np.ndarray,
    metrics: dict[str, float],
    video_name: str,
    out_path: str,
):
    video = (video_tensor.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
    t_len = video.shape[0]
    frame_idxs = np.linspace(0, t_len - 1, min(4, t_len), dtype=int)

    fig, axes = plt.subplots(1, len(frame_idxs), figsize=(16, 4.3))
    if len(frame_idxs) == 1:
        axes = [axes]

    for ax, t in zip(axes, frame_idxs):
        ax.imshow(video[t])
        gt_v = ~gt_occ[:, t]
        pr_v = ~pred_occ[:, t]

        # Linea errore dove il punto è visibile nel GT
        for n in range(gt_pts.shape[0]):
            if gt_v[n]:
                ax.plot(
                    [gt_pts[n, t, 0], pred_pts[n, t, 0]],
                    [gt_pts[n, t, 1], pred_pts[n, t, 1]],
                    color="#ef4444",
                    linewidth=0.9,
                    alpha=0.75,
                )

        if gt_v.any():
            ax.scatter(gt_pts[gt_v, t, 0], gt_pts[gt_v, t, 1], s=26, c="#16a34a", edgecolors="white", linewidths=0.6, label="GT vis")
        if pr_v.any():
            ax.scatter(pred_pts[pr_v, t, 0], pred_pts[pr_v, t, 1], s=22, c="#2563eb", marker="s", edgecolors="white", linewidths=0.5, label="VGGT vis")
        if (~pr_v).any():
            ax.scatter(pred_pts[~pr_v, t, 0], pred_pts[~pr_v, t, 1], s=24, c="#f97316", marker="x", linewidths=1.1, label="VGGT occ")

        ax.set_title(f"{video_name} — step {t}/{t_len - 1}", fontsize=10)
        ax.axis("off")

    axes[0].legend(loc="lower left", fontsize=7.5, framealpha=0.85)
    fig.suptitle(
        f"VGGT 2D su {video_name}  |  AJ: {metrics['AJ']:.1f}%   <δ^x_avg: {metrics['delta_avg']:.1f}%   OA: {metrics['OA']:.1f}%",
        fontsize=11,
        fontweight="bold",
    )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    max_frames = 10  # Tienilo basso (8-12) su RTX 3050 da 4-6 GB VRAM
    ds = TapVidDavisDataset(eval_size=(256, 256), query_mode="first")
    tracker = VGGTTracker(input_size=252)

    print(f"\n{'Video':<18} {'Fr':>3} {'Pti':>4} {'AJ':>7} {'delta':>7} {'OA':>7}")
    print("-" * 52)

    for i in range(len(ds)):
        s = ds[i]
        name = s["name"]
        if name not in SELECTED_VIDEOS:
            continue

        video = s["video"]      # [T, 3, 256, 256]
        pts = s["points"]       # [N, T, 2]
        occ = s["occluded"]     # [N, T]

        # Campionamento uniforme a max_frames per restare dentro la VRAM
        idxs = np.linspace(0, video.shape[0] - 1, min(max_frames, video.shape[0]), dtype=int)
        video_sub = video[idxs]
        pts_sub = pts[:, idxs, :]
        occ_sub = occ[:, idxs]

        # VGGT usa come query i punti sul frame 0 della sequenza campionata
        vis0 = ~occ_sub[:, 0]
        if not vis0.any():
            print(f"{name:<18} (nessun punto visibile al frame 0, salto)")
            continue

        pts_q = pts_sub[vis0]
        occ_q = occ_sub[vis0]
        query_xy = pts_q[:, 0, :]

        pred_pts, pred_occ, _ = tracker.track_2d(video_sub, query_xy)
        metrics = compute_tapvid_2d_metrics(pts_q, occ_q, pred_pts, pred_occ, exclude_query_frame=True)

        print(f"{name:<18} {len(idxs):>3} {pts_q.shape[0]:>4} {metrics['AJ']:>6.1f}% {metrics['delta_avg']:>6.1f}% {metrics['OA']:>6.1f}%")
        save_q2_comparison(
            video_sub, pts_q, occ_q, pred_pts, pred_occ, metrics,
            video_name=name,
            out_path=f"outputs/q2/vggt_{name}.png",
        )

    print("\nImmagini salvate in outputs/q2/ !")


if __name__ == "__main__":
    main()