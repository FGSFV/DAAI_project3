"""Genera i 5 grafici 2D/3D per la Sezione 3.4 (Q7-Q10) da outputs/q7_q10_3d/metrics_3d_all.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "figure.dpi": 140,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9,
})


def plot_summary_3d(summary: list[dict], out_path: Path) -> None:
    labels = [r["label"] for r in summary]
    aj = [r["aj_3d_glob"] * 100 for r in summary]
    apd = [r["apd_3d_glob"] * 100 for r in summary]
    oa = [r["oa"] * 100 for r in summary]

    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(x - w, aj, width=w, label="3D-AJ (global_median)", color="#1d4ed8")
    ax.bar(x, apd, width=w, label="APD_3D (global_median)", color="#0ea5e9")
    ax.bar(x + w, oa, width=w, label="OA", color="#64748b")
    for i, val in enumerate(aj):
        ax.text(x[i] - w, val + 1.0, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_ylabel("Punteggio (%)")
    ax.set_title("Confronto 3D su TAPVid-3D minival (Sezione 3.4 — Q7-Q10)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_scaling_gap(summary: list[dict], out_path: Path) -> None:
    pts = [r for r in summary if r["aj_3d_traj"] is not None]
    if not pts:
        return
    labels = [r["label"] for r in pts]
    g = [r["aj_3d_glob"] * 100 for r in pts]
    t = [r["aj_3d_traj"] * 100 for r in pts]

    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.0, max(4.0, len(labels) * 0.6)))
    for i in range(len(labels)):
        ax.plot([g[i], t[i]], [y[i], y[i]], color="#94a3b8", linewidth=2.0)
    ax.scatter(g, y, color="#1d4ed8", s=65, label="global_median", zorder=3)
    ax.scatter(t, y, color="#059669", s=65, label="per_trajectory", zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("3D-AJ (%)")
    ax.set_title("Impatto dello scaling: global_median vs per_trajectory")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_heatmap_clips(data: dict, out_path: Path) -> None:
    clips = data["meta"]["clips"]
    summary = data["summary"]
    methods = [r["method"] for r in summary]
    labels = [r["label"] for r in summary]

    mat = np.full((len(methods), len(clips)), np.nan, dtype=np.float32)
    for r_i, m in enumerate(methods):
        per_c = data["global_median"].get(m, {})
        for c_i, clip in enumerate(clips):
            if clip in per_c:
                mat[r_i, c_i] = per_c[clip]["aj_3d"] * 100.0

    fig, ax = plt.subplots(figsize=(max(8.0, len(clips) * 1.4), max(4.0, len(methods) * 0.55)))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(clips)))
    ax.set_xticklabels(clips, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels(labels)
    ax.set_title("3D-AJ (%) per Clip e Metodo (global_median)")

    for r_i in range(mat.shape[0]):
        for c_i in range(mat.shape[1]):
            if not np.isnan(mat[r_i, c_i]):
                v = mat[r_i, c_i]
                ax.text(c_i, r_i, f"{v:.1f}", ha="center", va="center", color=("white" if v > 55 else "#0f172a"), fontsize=8)

    fig.colorbar(im, ax=ax, label="3D-AJ (%)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_2d_vs_3d_error(summary: list[dict], out_path: Path) -> None:
    pts = [r for r in summary if r["reproj_err_px"] is not None and r["median_err_m"] is not None]
    if not pts:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    for r in pts:
        ax1.scatter(r["reproj_err_px"], r["median_err_m"], s=70, color="#1d4ed8")
        ax1.annotate(r["label"], (r["reproj_err_px"], r["median_err_m"]), xytext=(5, 4), textcoords="offset points", fontsize=7.5)
        ax2.scatter(r["depth_absrel"], r["median_err_m"], s=70, color="#0ea5e9")
        ax2.annotate(r["label"], (r["depth_absrel"], r["median_err_m"]), xytext=(5, 4), textcoords="offset points", fontsize=7.5)

    ax1.set_xlabel("Errore riproiezione 2D mediano (px)")
    ax1.set_ylabel("Errore 3D mediano (m)")
    ax1.set_title("Errore 2D vs Errore 3D (Q9)")
    ax1.grid(alpha=0.25)

    ax2.set_xlabel("Errore depth AbsRel mediano")
    ax2.set_ylabel("Errore 3D mediano (m)")
    ax2.set_title("Errore Depth vs Errore 3D (Q9)")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_trajectories_3d(results_dir: Path, clip_name: str, methods: list[str], out_path: Path) -> None:
    avail = [m for m in methods if (results_dir / "predictions_3d" / m / f"{clip_name}.npz").exists()]
    if not avail:
        return

    first = np.load(results_dir / "predictions_3d" / avail[0] / f"{clip_name}.npz")
    gt_3d = first["gt_3d"]
    gt_vis = first["gt_visible"]

    # Seleziona fino a 4 traiettorie ben visibili
    vis_counts = gt_vis.sum(axis=1)
    top_idx = np.argsort(vis_counts)[::-1][:4]

    fig = plt.figure(figsize=(8.6, 6.2))
    ax = fig.add_subplot(111, projection="3d")
    for k, i in enumerate(top_idx):
        vm = gt_vis[i]
        ax.plot(gt_3d[i, vm, 0], gt_3d[i, vm, 2], -gt_3d[i, vm, 1], color="#16a34a", linewidth=2.0, label=("GT" if k == 0 else None))

    colors = ["#1d4ed8", "#dc2626", "#d97706", "#7c3aed"]
    for m_i, m in enumerate(avail[:4]):
        npz = np.load(results_dir / "predictions_3d" / m / f"{clip_name}.npz")
        pr = npz["pred_3d"]
        c = colors[m_i % len(colors)]
        for k, i in enumerate(top_idx):
            vm = gt_vis[i]
            ax.plot(pr[i, vm, 0], pr[i, vm, 2], -pr[i, vm, 1], color=c, linestyle="--", linewidth=1.2, alpha=0.85, label=(m if k == 0 else None))

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z depth (m)")
    ax.set_zlabel("-Y (m)")
    ax.set_title(f"Traiettorie 3D — {clip_name}")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Figure 3D Sezione 3.4 (Q7-Q10)")
    parser.add_argument("--results-dir", type=Path, default=Path("outputs/q7_q10_3d"))
    parser.add_argument("--clip", type=str, default="basketball_20")
    args = parser.parse_args()

    json_path = args.results_dir / "metrics_3d_all.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Manca {json_path}. Esegui prima: python -m utils.run_q7_q10_3d")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    plot_summary_3d(data["summary"], args.results_dir / "fig1_summary_3d_methods.png")
    plot_scaling_gap(data["summary"], args.results_dir / "fig2_scaling_gap_global_vs_traj.png")
    plot_heatmap_clips(data, args.results_dir / "fig3_heatmap_3daj_by_clip.png")
    plot_2d_vs_3d_error(data["summary"], args.results_dir / "fig4_2d_vs_3d_error.png")
    plot_trajectories_3d(
        args.results_dir,
        args.clip,
        ["vggt_3d", "cotracker3_3d", "const_vel_3d", "dinov3_sim_3d"],
        args.results_dir / f"fig5_trajectories_3d_{args.clip}.png",
    )
    print(f"Figure 3D salvate in: {args.results_dir}")


if __name__ == "__main__":
    main()
