from __future__ import annotations

import gc
import os
import numpy as np
import matplotlib.pyplot as plt
import torch

from data.tapvid_dataloader import TapVidDavisDataset
from data.tapvid3d_dataloader import TapVid3DDataset, project_3d_to_2d
from utils.metrics import compute_tapvid_2d_metrics, compute_tapvid_3d_metrics


DAVIS_VIDEOS = [
    "parkour",
    "bmx-trees",
    "dance-twirl",
    "drift-straight",
    "motocross-jump",
    "libby",
    "blackswan",  # controllo facile
]


def _free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def save_2d_compare_fig(
    video_t: torch.Tensor,
    gt_pts: np.ndarray,
    gt_occ: np.ndarray,
    vggt_pts: np.ndarray,
    vggt_occ: np.ndarray,
    d4rt_pts: np.ndarray,
    d4rt_occ: np.ndarray,
    m_vggt: dict[str, float],
    m_d4rt: dict[str, float],
    name: str,
    out_path: str,
):
    video = (video_t.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
    t_len = video.shape[0]
    idxs = np.linspace(0, t_len - 1, min(4, t_len), dtype=int)

    fig, axes = plt.subplots(1, len(idxs), figsize=(16, 4.4))
    if len(idxs) == 1:
        axes = [axes]

    for ax, t in zip(axes, idxs):
        ax.imshow(video[t])
        gv = ~gt_occ[:, t]
        vv = ~vggt_occ[:, t]
        dv = ~d4rt_occ[:, t]

        if gv.any():
            ax.scatter(gt_pts[gv, t, 0], gt_pts[gv, t, 1], s=28, c="#16a34a", edgecolors="white", linewidths=0.5, label="GT")
        if vv.any():
            ax.scatter(vggt_pts[vv, t, 0], vggt_pts[vv, t, 1], s=22, c="#2563eb", marker="s", edgecolors="white", linewidths=0.4, label="VGGT")
        if dv.any():
            ax.scatter(d4rt_pts[dv, t, 0], d4rt_pts[dv, t, 1], s=24, c="#ea580c", marker="^", edgecolors="white", linewidths=0.4, label="OpenD4RT")
        ax.set_title(f"{name} — step {t}/{t_len - 1}", fontsize=10)
        ax.axis("off")

    axes[0].legend(loc="lower left", fontsize=7.5, framealpha=0.85)
    fig.suptitle(
        f"{name}  |  VGGT AJ={m_vggt['AJ']:.1f}% OA={m_vggt['OA']:.1f}%   "
        f"||   OpenD4RT AJ={m_d4rt['AJ']:.1f}% OA={m_d4rt['OA']:.1f}%",
        fontsize=10.5,
        fontweight="bold",
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_3d_compare_fig(
    sample_video: torch.Tensor | None,
    gt_xyz: np.ndarray,
    gt_vis: np.ndarray,
    pr_xyz: np.ndarray,
    pr_vis: np.ndarray,
    intrinsics: np.ndarray,
    metrics: dict[str, float],
    title: str,
    out_path: str,
):
    fig = plt.figure(figsize=(13, 5))
    ax1 = fig.add_subplot(1, 2, 1)
    if sample_video is not None:
        frame_mid = sample_video.shape[0] // 2
        ax1.imshow((sample_video[frame_mid].permute(1, 2, 0).numpy() * 255).astype(np.uint8))
        gt_2d = project_3d_to_2d(gt_xyz, intrinsics)
        pr_2d = project_3d_to_2d(pr_xyz, intrinsics)
        gv = gt_vis[frame_mid]
        pv = pr_vis[frame_mid]
        if gv.any():
            ax1.scatter(gt_2d[frame_mid, gv, 0], gt_2d[frame_mid, gv, 1], s=22, c="#16a34a", label="GT")
        if pv.any():
            ax1.scatter(pr_2d[frame_mid, pv, 0], pr_2d[frame_mid, pv, 1], s=20, c="#ea580c", marker="^", label="OpenD4RT")
        ax1.legend(loc="lower left", fontsize=8)
    ax1.set_title(f"{title} — riproiezione frame centrale")
    ax1.axis("off")

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    q_len = gt_xyz.shape[1]
    step = max(1, q_len // 15)
    for q in range(0, q_len, step):
        gv = gt_vis[:, q]
        pv = pr_vis[:, q]
        if gv.sum() >= 2:
            ax2.plot(gt_xyz[gv, q, 0], gt_xyz[gv, q, 2], -gt_xyz[gv, q, 1], c="#16a34a", alpha=0.8, linewidth=1.2)
        if pv.sum() >= 2:
            ax2.plot(pr_xyz[pv, q, 0], pr_xyz[pv, q, 2], -pr_xyz[pv, q, 1], c="#ea580c", alpha=0.75, linestyle="--", linewidth=1.0)
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Z (m)")
    ax2.set_zlabel("-Y (m)")
    ax2.set_title(f"3D-AJ={metrics['3D_AJ']:.1f}%  APD={metrics['APD_3D']:.1f}%  OA={metrics['OA']:.1f}%")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    max_frames_2d = 10   # sicuro su RTX 3050 4-6 GB
    max_frames_3d = 12
    max_3d_clips = 5

    # ---------------- PARTE 2D: prepara cache clip DAVIS ----------------
    ds2d = TapVidDavisDataset(eval_size=(256, 256), query_mode="first")
    davis_items = []
    for i in range(len(ds2d)):
        s = ds2d[i]
        if s["name"] not in DAVIS_VIDEOS:
            continue
        idxs = np.linspace(0, s["video"].shape[0] - 1, min(max_frames_2d, s["video"].shape[0]), dtype=int)
        v_sub = s["video"][idxs]
        pts_sub = s["points"][:, idxs, :]
        occ_sub = s["occluded"][:, idxs]
        vis0 = ~occ_sub[:, 0]
        if not vis0.any():
            continue
        davis_items.append((s["name"], v_sub, pts_sub[vis0], occ_sub[vis0]))

    # 1) Esegui VGGT da solo e poi libera la GPU
    from models.vggt_tracker import VGGTTracker
    vggt = VGGTTracker(input_size=252)
    vggt_results = {}
    for name, v_sub, pts_q, occ_q in davis_items:
        p_pts, p_occ, _ = vggt.track_2d(v_sub, pts_q[:, 0, :])
        m = compute_tapvid_2d_metrics(pts_q, occ_q, p_pts, p_occ, exclude_query_frame=True)
        vggt_results[name] = (p_pts, p_occ, m)
    del vggt
    _free_gpu()

    # 2) Esegui OpenD4RT da solo su 2D
    from models.opend4rt_tracker import OpenD4RTTracker
    d4rt = OpenD4RTTracker(image_hw=(256, 256), query_chunk_size=1024)

    print("\n=== CONFRONTO 2D — TAP-Vid-DAVIS (10 frame) ===")
    print(f"{'Video':<16} | {'VGGT AJ':>8} {'d_avg':>6} {'OA':>6} | {'D4RT AJ':>8} {'d_avg':>6} {'OA':>6}")
    print("-" * 70)
    for name, v_sub, pts_q, occ_q in davis_items:
        v_pts, v_occ, m_v = vggt_results[name]
        out_d = d4rt.track(v_sub, pts_q[:, 0, :])
        d_pts, d_occ = out_d["tracks_uv_px"], out_d["pred_occluded"]
        m_d = compute_tapvid_2d_metrics(pts_q, occ_q, d_pts, d_occ, exclude_query_frame=True)
        print(
            f"{name:<16} | {m_v['AJ']:>7.1f}% {m_v['delta_avg']:>5.1f}% {m_v['OA']:>5.1f}% "
            f"| {m_d['AJ']:>7.1f}% {m_d['delta_avg']:>5.1f}% {m_d['OA']:>5.1f}%"
        )
        save_2d_compare_fig(
            v_sub, pts_q, occ_q, v_pts, v_occ, d_pts, d_occ, m_v, m_d,
            name=name,
            out_path=f"outputs/q2_compare/2d_{name}.png",
        )

    # ---------------- PARTE 3D: OpenD4RT nativo su TAPVid-3D pstudio ----------------
    ds3d = TapVid3DDataset("dataset/tapvid3d_minival")
    if len(ds3d) == 0:
        print("\nNessuna clip trovata in dataset/tapvid3d_minival/ — salto la parte 3D.")
        return

    print("\n=== CONFRONTO 3D — OpenD4RT nativo su TAPVid-3D ===")
    print(f"{'Clip':<28} {'3D-AJ':>8} {'APD_3D':>8} {'OA':>7}")
    print("-" * 55)
    done = 0
    for i in range(len(ds3d)):
        if done >= max_3d_clips:
            break
        s = ds3d[i]
        if s["video"] is None:
            continue
        vid = s["video"]
        idxs = np.linspace(0, vid.shape[0] - 1, min(max_frames_3d, vid.shape[0]), dtype=int)
        v_sub = vid[idxs]                        # [T, 3, H, W]
        xyz_sub = s["tracks_xyz"][idxs]          # [T, Q, 3]
        vis_sub = s["visibility"][idxs]          # [T, Q]
        pts2d_0 = s["points_2d"][idxs[0]]        # [Q, 2]
        vis0 = vis_sub[0]
        if not vis0.any():
            continue

        xyz_q = xyz_sub[:, vis0, :]              # [T, Q', 3]
        vis_q = vis_sub[:, vis0]                 # [T, Q']
        q_xy = pts2d_0[vis0]                     # [Q', 2]

        out_d = d4rt.track(v_sub, q_xy)
        pr_xyz = np.transpose(out_d["tracks_xyz"], (1, 0, 2))        # [T, Q', 3]
        pr_vis = np.transpose(~out_d["pred_occluded"], (1, 0))       # [T, Q']

        orig_hw = (v_sub.shape[2], v_sub.shape[3])
        m3d = compute_tapvid_3d_metrics(
            xyz_q, vis_q, pr_xyz, pr_vis,
            intrinsics=s["intrinsics"],
            orig_size=orig_hw,
            eval_size=(256, 256),
            scaling="global_median",
        )
        print(f"{s['name'][:27]:<28} {m3d['3D_AJ']:>7.1f}% {m3d['APD_3D']:>7.1f}% {m3d['OA']:>6.1f}%")
        save_3d_compare_fig(
            v_sub, xyz_q, vis_q, pr_xyz, pr_vis, s["intrinsics"], m3d,
            title=f"{s['subset']}/{s['name']}",
            out_path=f"outputs/q2_compare/3d_{s['name']}.png",
        )
        done += 1

    print("\nFatto! Tutte le figure per Q2 sono in outputs/q2_compare/ !")


if __name__ == "__main__":
    main()