from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt
from data.tapvid3d_dataloader import TapVid3DDataset


def save_3d_preview(sample: dict, out_path: str):
    xyz = sample["tracks_xyz"]    # [T, Q, 3]
    vis = sample["visibility"]    # [T, Q]
    pts2d = sample["points_2d"]   # [T, Q, 2]
    video = sample["video"]
    t_len, q_len, _ = xyz.shape

    fig = plt.figure(figsize=(13, 5))

    # Pannello sinistro: riproiezione 2D sul primo frame (se il video è dentro l'.npz)
    ax1 = fig.add_subplot(1, 2, 1)
    if video is not None:
        frame0 = (video[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        ax1.imshow(frame0)
    v0 = vis[0]
    ax1.scatter(pts2d[0, v0, 0], pts2d[0, v0, 1], s=18, c="#16a34a", edgecolors="white", linewidths=0.4)
    ax1.set_title(f"{sample['subset']} / {sample['name']} — frame 0 ({q_len} tracce)")
    ax1.axis("off")

    # Pannello destro: alcune traiettorie 3D campionate
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    step = max(1, q_len // 40)
    cmap = plt.cm.turbo
    sel = list(range(0, q_len, step))
    for idx_i, q in enumerate(sel):
        valid = vis[:, q]
        if valid.sum() < 2:
            continue
        ax2.plot(
            xyz[valid, q, 0],
            xyz[valid, q, 2],
            -xyz[valid, q, 1],
            color=cmap(idx_i / max(1, len(sel) - 1)),
            linewidth=1.1,
            alpha=0.85,
        )
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Z (profondità, m)")
    ax2.set_zlabel("-Y (m)")
    ax2.set_title(f"Traiettorie 3D ({t_len} frame)")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nAnteprima 3D salvata in: {out_path}")


def main():
    ds = TapVid3DDataset("dataset/tapvid3d_minival")
    if len(ds) == 0:
        print("Nessun file .npz/.npy trovato in dataset/tapvid3d_minival/.")
        print("Genera prima le clip con google-deepmind/tapnet (adt, drivetrack o pstudio) e copiale lì dentro.")
        return

    print(f"Trovate {len(ds)} clip in TAPVid-3D.")
    print(f"{'Subset':<12} {'Clip':<28} {'Fr':>4} {'Pti':>5} {'%Occl':>7} {'Z min/max (m)':>16}")
    print("-" * 78)

    for i in range(min(len(ds), 30)):
        s = ds[i]
        xyz = s["tracks_xyz"]
        vis = s["visibility"]
        pct_occ = 100.0 * (1.0 - vis.mean())
        z_vals = xyz[..., 2][vis]
        z_str = f"{z_vals.min():.1f} / {z_vals.max():.1f}" if z_vals.size > 0 else "n/a"
        print(f"{s['subset']:<12} {s['name'][:27]:<28} {xyz.shape[0]:>4} {xyz.shape[1]:>5} {pct_occ:>6.1f}% {z_str:>16}")

    save_3d_preview(ds[0], "outputs/tapvid3d_preview_0.png")


if __name__ == "__main__":
    main()