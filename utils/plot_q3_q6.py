"""Genera figure ad alta risoluzione per Q3-Q6 a partire da outputs/q3_q6_2d/metrics_all.json."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "figure.dpi": 140,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9,
})


def plot_summary_bars(summary: list[dict], out_path: Path) -> None:
    labels = [r["label"] for r in summary]
    aj = [r["aj"] * 100 for r in summary]
    da = [r["delta_avg"] * 100 for r in summary]
    oa = [r["oa"] * 100 for r in summary]

    x = np.arange(len(labels))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(x - w, aj, width=w, label="AJ", color="#1d4ed8")
    ax.bar(x, da, width=w, label="delta_avg", color="#0ea5e9")
    ax.bar(x + w, oa, width=w, label="OA", color="#64748b")

    for i, val in enumerate(aj):
        ax.text(x[i] - w, val + 1.0, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_ylabel("Punteggio (%)")
    ax.set_title("Confronto 2D su TAP-Vid-DAVIS — Tutti i metodi (Sezione 3.3)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_heatmap_aj(data: dict, out_path: Path) -> None:
    videos = data["meta"]["videos"]
    summary = data["summary"]
    methods = [r["method"] for r in summary]
    m_labels = [r["label"] for r in summary]

    mat = np.full((len(methods), len(videos)), np.nan, dtype=np.float32)
    for r_i, m_key in enumerate(methods):
        per_vid = data["per_video"].get(m_key, {})
        for c_i, v in enumerate(videos):
            if v in per_vid:
                mat[r_i, c_i] = per_vid[v]["aj"] * 100.0

    fig, ax = plt.subplots(figsize=(max(8.5, len(videos) * 1.15), max(4.2, len(methods) * 0.55)))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(videos)))
    ax.set_xticklabels(videos, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels(m_labels)
    ax.set_title("AJ (%) per Video e Metodo — Pattern di Occlusione e Moto")

    for r_i in range(mat.shape[0]):
        for c_i in range(mat.shape[1]):
            if not np.isnan(mat[r_i, c_i]):
                val = mat[r_i, c_i]
                color = "white" if val > 55 else "#0f172a"
                ax.text(c_i, r_i, f"{val:.1f}", ha="center", va="center", color=color, fontsize=8)

    fig.colorbar(im, ax=ax, label="AJ (%)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_occlusion_vs_aj(data: dict, out_path: Path) -> None:
    videos = data["meta"]["videos"]
    stats = data["video_stats"]
    occ_vals = np.array([stats[v]["occ_rate"] * 100.0 for v in videos])
    spd_vals = np.array([stats[v]["mean_speed_px"] for v in videos])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    cmap = plt.get_cmap("tab10")
    for idx, r in enumerate(data["summary"]):
        m_key = r["method"]
        per_vid = data["per_video"].get(m_key, {})
        xs_o, ys_o, xs_s, ys_s = [], [], [], []
        for v_i, v in enumerate(videos):
            if v in per_vid:
                xs_o.append(occ_vals[v_i])
                ys_o.append(per_vid[v]["aj"] * 100.0)
                xs_s.append(spd_vals[v_i])
                ys_s.append(per_vid[v]["aj"] * 100.0)
        color = cmap(idx % 10)
        order_o = np.argsort(xs_o)
        order_s = np.argsort(xs_s)
        ax1.plot(np.array(xs_o)[order_o], np.array(ys_o)[order_o], marker="o", linewidth=1.2, markersize=4, label=r["label"], color=color)
        ax2.plot(np.array(xs_s)[order_s], np.array(ys_s)[order_s], marker="o", linewidth=1.2, markersize=4, color=color)

    ax1.set_xlabel("Tasso di occlusione nel clip (%)")
    ax1.set_ylabel("AJ (%)")
    ax1.set_title("Sensibilita alle occlusioni")
    ax1.grid(alpha=0.25)

    ax2.set_xlabel("Velocita media (px/frame)")
    ax2.set_ylabel("AJ (%)")
    ax2.set_title("Sensibilita alla velocita di moto")
    ax2.grid(alpha=0.25)

    ax1.legend(frameon=False, fontsize=7.5, loc="best")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_runtime_vs_aj(summary: list[dict], out_path: Path) -> None:
    pts = [r for r in summary if r["avg_sec"] is not None]
    if not pts:
        return

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for r in pts:
        x = r["avg_sec"]
        y = r["aj"] * 100.0
        ax.scatter(x, y, s=70, color="#1d4ed8")
        ax.annotate(r["label"], (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8)

    ax.set_xlabel("Tempo medio per video (s) — scala log")
    ax.set_xscale("log")
    ax.set_ylabel("AJ medio (%)")
    ax.set_title("Trade-off Accuratezza vs Costo Computazionale")
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_qualitative_strip(
    davis_pkl: Path,
    results_dir: Path,
    video_name: str,
    num_frames: int,
    methods: list[str],
    out_path: Path,
) -> None:
    if not davis_pkl.exists():
        return
    available = [m for m in methods if (results_dir / "predictions" / m / f"{video_name}.npz").exists()]
    if not available:
        return

    with open(davis_pkl, "rb") as f:
        davis = pickle.load(f)
    if video_name not in davis:
        return

    video = np.asarray(davis[video_name]["video"])
    idx = np.linspace(0, video.shape[0] - 1, num_frames, dtype=int) if (num_frames > 0 and num_frames < video.shape[0]) else np.arange(video.shape[0])
    frames = video[idx]
    t_show = [0, len(frames) // 2, len(frames) - 1]

    fig, axes = plt.subplots(len(available), len(t_show), figsize=(9.6, 2.7 * len(available)))
    if len(available) == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_i, m in enumerate(available):
        npz = np.load(results_dir / "predictions" / m / f"{video_name}.npz")
        pt, pv = npz["pred_tracks"], npz["pred_visible"]
        gt, go = npz["gt_tracks"], npz["gt_occluded"]
        for c_i, t in enumerate(t_show):
            ax = axes[r_i, c_i]
            ax.imshow(frames[t])
            vis_gt = ~go[:, t]
            ax.scatter(gt[vis_gt, t, 0], gt[vis_gt, t, 1], s=22, facecolors="none", edgecolors="#22c55e", linewidths=1.3, label="GT")
            ax.scatter(pt[pv[:, t], t, 0], pt[pv[:, t], t, 1], s=14, c="#ef4444", marker="x", label="Pred")
            ax.set_xticks([])
            ax.set_yticks([])
            if c_i == 0:
                ax.set_ylabel(m, fontsize=9, fontweight="bold")
            if r_i == 0:
                ax.set_title(f"{video_name} — frame {t}")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Grafici Sezione 3.3 (Q3-Q6)")
    parser.add_argument("--results-dir", type=Path, default=Path("outputs/q3_q6_2d"))
    parser.add_argument("--davis-pkl", type=Path, default=Path("dataset/tapvid_davis/tapvid_davis.pkl"))
    parser.add_argument("--qual-video", type=str, default="libby")
    args = parser.parse_args()

    json_path = args.results_dir / "metrics_all.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Manca {json_path}. Esegui prima: python -m utils.run_q3_q6_2d")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    plot_summary_bars(data["summary"], args.results_dir / "fig1_summary_8methods.png")
    plot_heatmap_aj(data, args.results_dir / "fig2_heatmap_aj_by_video.png")
    plot_occlusion_vs_aj(data, args.results_dir / "fig3_occlusion_vs_aj.png")
    plot_runtime_vs_aj(data["summary"], args.results_dir / "fig5_runtime_vs_aj.png")
    plot_qualitative_strip(
        args.davis_pkl,
        args.results_dir,
        args.qual_video,
        int(data["meta"]["num_frames"]),
        ["lk", "dinov3_sim", "dinov3_proto", "lk_dinov3", "dinov3_cv", "cotracker3"],
        args.results_dir / f"fig4_qualitative_{args.qual_video}.png",
    )
    print(f"Figure salvate in: {args.results_dir}")


if __name__ == "__main__":
    main()
