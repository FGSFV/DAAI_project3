from __future__ import annotations
import os
import numpy as np
import matplotlib.pyplot as plt
from data.tapvid_dataloader import TapVidDavisDataset


def count_segments(vis_row: np.ndarray) -> int:
    """Conta quanti segmenti visibili separati da occlusione ci sono in una traccia."""
    padded = np.concatenate(([False], vis_row, [False]))
    starts = np.sum(~padded[:-1] & padded[1:])
    return int(starts)


def save_preview(sample: dict, out_path: str):
    video = (sample["video"].permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
    pts = sample["points"]
    vis = sample["visible"]
    t_len = video.shape[0]
    frame_indices = np.linspace(0, t_len - 1, 4, dtype=int)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, t in zip(axes, frame_indices):
        ax.imshow(video[t])
        # Punti visibili in verde, occlusi in rosso (con 'x')
        v_mask = vis[:, t]
        if v_mask.any():
            ax.scatter(pts[v_mask, t, 0], pts[v_mask, t, 1], s=28, c="#16a34a", edgecolors="white", linewidths=0.7)
        if (~v_mask).any():
            ax.scatter(pts[~v_mask, t, 0], pts[~v_mask, t, 1], s=28, c="#dc2626", marker="x", linewidths=1.2)
        ax.set_title(f"{sample['name']} — frame {t}/{t_len - 1}", fontsize=10)
        ax.axis("off")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nAnteprima salvata in: {out_path}")


def main():
    ds = TapVidDavisDataset(eval_size=(256, 256))
    print(f"{'Video':<22} {'Frame':>5} {'Punti':>5} {'%Occl':>7} {'Vel px/fr':>10} {'Tracce>=2seg':>13}")
    print("-" * 68)

    for i in range(len(ds)):
        s = ds[i]
        pts = s["points"]       # [N, T, 2]
        vis = s["visible"]      # [N, T]
        t_len = pts.shape[1]
        n_pts = pts.shape[0]
        pct_occ = 100.0 * (1.0 - vis.mean())

        # Velocità media solo su coppie di frame consecutivi in cui il punto è visibile
        both_vis = vis[:, :-1] & vis[:, 1:]
        if both_vis.any():
            disp = np.linalg.norm(pts[:, 1:, :] - pts[:, :-1, :], axis=-1)
            mean_vel = float(disp[both_vis].mean())
        else:
            mean_vel = 0.0

        multi_seg = sum(count_segments(vis[k]) >= 2 for k in range(n_pts))
        print(f"{s['name']:<22} {t_len:>5} {n_pts:>5} {pct_occ:>6.1f}% {mean_vel:>10.2f} {multi_seg:>13}")

    nomi_scelti = {"parkour", "bmx-trees", "dance-twirl", "drift-straight", "motocross-jump", "libby", "blackswan"}
    for i in range(len(ds)):
        if ds[i]["name"] in nomi_scelti:
            save_preview(ds[i], f"outputs/davis_{ds[i]['name']}.png")


if __name__ == "__main__":
    main()