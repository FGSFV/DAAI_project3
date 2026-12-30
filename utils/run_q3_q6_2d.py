"""Benchmark unificato Sezione 3.3 (Q3-Q6) — 6 baseline 2D + VGGT + OpenD4RT.

Caratteristiche principali:
- Auto-contenuto per caricamento dataset/tapvid_davis/tapvid_davis.pkl e metriche
  ufficiali TAP-Vid 2D (AJ, delta_avg, OA con exclude_query_frame=True).
- Estrae DINOv3 UNA sola volta per video e mette in cache le feature su disco.
- Scarica automaticamente i modelli dalla VRAM tra una famiglia e l'altra (4 GB safe).
- Salva predizioni grezze (.npz) per riusarle direttamente nella Sezione 3.4 (3D).
- Importa opzionalmente i risultati Q2 gia ottenuti di VGGT e OpenD4RT
  (--use-q2-reference) senza doverli rieseguire localmente.

Esempio locale rapido (5 baseline leggere):
    python -m utils.run_q3_q6_2d --methods lk,dinov3_sim,dinov3_proto,lk_dinov3,dinov3_cv --use-q2-reference

Esempio completo con CoTracker3:
    python -m utils.run_q3_q6_2d --methods all --use-q2-reference
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Permette esecuzione sia come "python -m utils.run_q3_q6_2d" sia diretta
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.baselines_2d import (
    track_dinov3_const_vel,
    track_dinov3_prototype,
    track_dinov3_similarity,
    track_lk_dinov3,
    track_pyramidal_lk,
)
from models.cotracker3_tracker import CoTracker3Wrapper
from models.dinov3_features import DEFAULT_DINOV3_MODEL, DINOv3FeatureExtractor

DEFAULT_VIDEOS = [
    "blackswan",
    "bmx-trees",
    "dance-twirl",
    "drift-straight",
    "libby",
    "motocross-jump",
    "parkour",
]

METHOD_LABELS = {
    "lk": "Pyramidal LK",
    "dinov3_sim": "DINOv3 Similarity",
    "dinov3_proto": "DINOv3 Prototype",
    "lk_dinov3": "LK + DINOv3",
    "dinov3_cv": "DINOv3 + Const. Vel.",
    "cotracker3": "CoTracker3",
    "vggt": "VGGT",
    "opend4rt": "OpenD4RT",
}

# Risultati Q2 reali gia misurati su TAP-Vid-DAVIS (10 frame uniformi, exclude_query_frame=True)
Q2_REFERENCE_10F = {
    "vggt": {
        "blackswan": {"aj": 0.561, "delta_avg": 0.636, "oa": 1.000},
        "bmx-trees": {"aj": 0.000, "delta_avg": 0.000, "oa": 0.519},
        "dance-twirl": {"aj": 0.023, "delta_avg": 0.190, "oa": 0.237},
        "drift-straight": {"aj": 0.215, "delta_avg": 0.316, "oa": 0.894},
        "libby": {"aj": 0.000, "delta_avg": 0.000, "oa": 0.511},
        "motocross-jump": {"aj": 0.000, "delta_avg": 0.000, "oa": 0.727},
        "parkour": {"aj": 0.000, "delta_avg": 0.000, "oa": 0.600},
    },
    "opend4rt": {
        "blackswan": {"aj": 0.568, "delta_avg": 0.662, "oa": 0.978},
        "bmx-trees": {"aj": 0.141, "delta_avg": 0.301, "oa": 0.546},
        "dance-twirl": {"aj": 0.031, "delta_avg": 0.228, "oa": 0.329},
        "drift-straight": {"aj": 0.013, "delta_avg": 0.142, "oa": 0.801},
        "libby": {"aj": 0.195, "delta_avg": 0.300, "oa": 0.622},
        "motocross-jump": {"aj": 0.000, "delta_avg": 0.006, "oa": 0.737},
        "parkour": {"aj": 0.059, "delta_avg": 0.105, "oa": 0.711},
    },
}


def load_tapvid_davis(pkl_path: Path) -> Dict[str, dict]:
    if not pkl_path.exists():
        raise FileNotFoundError(
            f"File non trovato: {pkl_path}. Esegui prima: python -m utils.download_tapvid"
        )
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, dict):
        raise RuntimeError(f"Formato inatteso in {pkl_path}: atteso dict, trovato {type(data)}")
    return data


def subsample_clip(
    sample: dict,
    num_frames: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Estrae frame RGB [T,H,W,3], gt_points [N,T,2] px, gt_occluded [N,T], queries_txy [N,3]."""
    video = np.asarray(sample["video"])  # [T, H, W, 3] uint8
    points_norm = np.asarray(sample["points"], dtype=np.float32)  # [N, T, 2] in [0, 1]
    occluded = np.asarray(sample["occluded"], dtype=bool)  # [N, T]

    t_orig, h, w, _ = video.shape
    if num_frames > 0 and num_frames < t_orig:
        frame_idx = np.linspace(0, t_orig - 1, num_frames, dtype=int)
    else:
        frame_idx = np.arange(t_orig, dtype=int)

    video_sub = video[frame_idx]
    pts_sub = points_norm[:, frame_idx, :].copy()
    occ_sub = occluded[:, frame_idx].copy()

    # Conversione coordinate normalizzate [0,1] -> pixel (x*W, y*H)
    pts_px = np.empty_like(pts_sub)
    pts_px[..., 0] = pts_sub[..., 0] * w
    pts_px[..., 1] = pts_sub[..., 1] * h

    # Seleziona solo traiettorie con almeno un frame visibile nel sottoinsieme
    vis_sub = ~occ_sub
    valid_mask = vis_sub.any(axis=1)
    pts_px = pts_px[valid_mask]
    occ_sub = occ_sub[valid_mask]
    vis_sub = ~occ_sub

    # Query = primo frame visibile di ciascuna traiettoria (convenzione query_first)
    t_q = np.argmax(vis_sub, axis=1).astype(np.int32)
    n_idx = np.arange(pts_px.shape[0])
    queries_txy = np.stack(
        [t_q.astype(np.float32), pts_px[n_idx, t_q, 0], pts_px[n_idx, t_q, 1]],
        axis=1,
    )

    # Statistiche del sottoinsieme (per correlazione occlusioni / velocita)
    occ_rate = float(occ_sub.mean())
    speeds = []
    for i in range(pts_px.shape[0]):
        for t in range(1, pts_px.shape[1]):
            if vis_sub[i, t] and vis_sub[i, t - 1]:
                speeds.append(float(np.linalg.norm(pts_px[i, t] - pts_px[i, t - 1])))
    mean_speed = float(np.mean(speeds)) if speeds else 0.0
    stats = {"occ_rate": occ_rate, "mean_speed_px": mean_speed, "num_points": int(pts_px.shape[0])}
    return video_sub, pts_px, occ_sub, queries_txy, stats


def compute_tapvid_2d_metrics(
    gt_points_px: np.ndarray,
    gt_occluded: np.ndarray,
    pred_tracks_px: np.ndarray,
    pred_visible: np.ndarray,
    query_frames: np.ndarray,
    img_hw: Tuple[int, int],
    exclude_query_frame: bool = True,
    thresholds_256: Tuple[int, ...] = (1, 2, 4, 8, 16),
) -> Dict[str, float]:
    """Metriche ufficiali TAP-Vid 2D: AJ, delta_avg e OA su spazio normalizzato 256x256."""
    n_pts, t_len, _ = gt_points_px.shape
    h, w = img_hw

    eval_mask = np.ones((n_pts, t_len), dtype=bool)
    if exclude_query_frame:
        for i in range(n_pts):
            tq = int(np.clip(round(float(query_frames[i])), 0, t_len - 1))
            eval_mask[i, tq] = False

    gt_vis = (~gt_occluded) & eval_mask
    gt_occ = gt_occluded & eval_mask
    pred_vis = pred_visible.astype(bool)

    # Occlusion Accuracy (OA): frazione corretta di predizioni visibile/occluso
    oa_correct = ((pred_vis == (~gt_occluded)) & eval_mask).sum()
    oa_total = max(int(eval_mask.sum()), 1)
    oa = float(oa_correct) / float(oa_total)

    # Distanza Euclidea riscalata a 256x256 (standard TAP-Vid)
    sx = 256.0 / float(w)
    sy = 256.0 / float(h)
    dx = (pred_tracks_px[..., 0] - gt_points_px[..., 0]) * sx
    dy = (pred_tracks_px[..., 1] - gt_points_px[..., 1]) * sy
    dist = np.sqrt(dx * dx + dy * dy)

    deltas = []
    jaccards = []
    for thresh in thresholds_256:
        within = dist <= float(thresh)
        # delta_k: tra i punti realmente visibili, quanti entro soglia
        d_denom = int(gt_vis.sum())
        deltas.append(float((within & gt_vis).sum()) / float(d_denom) if d_denom > 0 else 0.0)

        # Jaccard_k: TP / (TP + FP + FN)
        tp = int((within & gt_vis & pred_vis).sum())
        fn = int((gt_vis & (~(within & pred_vis))).sum())
        fp = int((gt_occ & pred_vis).sum())
        j_denom = tp + fp + fn
        jaccards.append(float(tp) / float(j_denom) if j_denom > 0 else 0.0)

    return {
        "aj": float(np.mean(jaccards)),
        "delta_avg": float(np.mean(deltas)),
        "oa": oa,
    }


def _parse_methods(raw: str) -> List[str]:
    if raw.strip().lower() == "all":
        return ["lk", "dinov3_sim", "dinov3_proto", "lk_dinov3", "dinov3_cv", "cotracker3"]
    items = [x.strip() for x in raw.split(",") if x.strip()]
    allowed = set(METHOD_LABELS.keys())
    unknown = [x for x in items if x not in allowed]
    if unknown:
        raise ValueError(f"Metodi non validi: {unknown}. Validi: {sorted(allowed)}")
    return items


def _save_prediction(
    out_dir: Path,
    method: str,
    video_name: str,
    pred_tracks: np.ndarray,
    pred_vis: np.ndarray,
    gt_tracks: np.ndarray,
    gt_occ: np.ndarray,
    queries_txy: np.ndarray,
) -> None:
    pdir = out_dir / "predictions" / method
    pdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        pdir / f"{video_name}.npz",
        pred_tracks=pred_tracks.astype(np.float32),
        pred_visible=pred_vis.astype(bool),
        gt_tracks=gt_tracks.astype(np.float32),
        gt_occluded=gt_occ.astype(bool),
        queries_txy=queries_txy.astype(np.float32),
    )


def _format_table(summary_rows: List[dict]) -> str:
    header = f"{'Metodo':<22} | {'AJ':>7} | {'d_avg':>7} | {'OA':>7} | {'Tempo/vid':>10} | {'Fonte':<12}"
    sep = "-" * len(header)
    lines = [header, sep]
    for r in summary_rows:
        rt = f"{r['avg_sec']:.2f}s" if r["avg_sec"] is not None else "n/d"
        lines.append(
            f"{r['label']:<22} | {r['aj']*100:6.1f}% | {r['delta_avg']*100:6.1f}% | "
            f"{r['oa']*100:6.1f}% | {rt:>10} | {r['source']:<12}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 2D Sezione 3.3 (Q3-Q6)")
    parser.add_argument("--davis-pkl", type=Path, default=Path("dataset/tapvid_davis/tapvid_davis.pkl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/q3_q6_2d"))
    parser.add_argument("--videos", type=str, default=",".join(DEFAULT_VIDEOS), help="Lista separata da virgola o 'all'")
    parser.add_argument("--num-frames", type=int, default=10, help="Frame uniformi (0 = tutti)")
    parser.add_argument("--methods", type=str, default="all", help="all oppure lista es. lk,dinov3_sim,cotracker3")
    parser.add_argument("--dinov3-model", type=str, default=DEFAULT_DINOV3_MODEL)
    parser.add_argument("--dinov3-size", type=int, default=512)
    parser.add_argument("--dinov3-batch", type=int, default=2)
    parser.add_argument("--cotracker-mode", choices=["offline", "online"], default="offline")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--use-q2-reference", action="store_true", help="Include i numeri Q2 gia misurati per VGGT e OpenD4RT (10 frame)")
    parser.add_argument("--force-recompute-dinov3", action="store_true")
    parser.add_argument("--include-query-frame", action="store_true", help="Se omesso usa exclude_query_frame=True")
    args = parser.parse_args()

    exclude_q = not args.include_query_frame
    args.output_dir.mkdir(parents=True, exist_ok=True)
    methods = _parse_methods(args.methods)

    print(f"Caricamento dataset: {args.davis_pkl}")
    davis = load_tapvid_davis(args.davis_pkl)
    if args.videos.strip().lower() == "all":
        video_names = sorted(davis.keys())
    else:
        video_names = [v.strip() for v in args.videos.split(",") if v.strip()]
        missing = [v for v in video_names if v not in davis]
        if missing:
            raise KeyError(f"Video non presenti in DAVIS: {missing}")

    # Prepara clip e statistiche dataset
    clips = {}
    video_stats = {}
    for vname in video_names:
        vid, gt_pts, gt_occ, q_txy, st = subsample_clip(davis[vname], args.num_frames)
        clips[vname] = (vid, gt_pts, gt_occ, q_txy)
        video_stats[vname] = st

    results: Dict[str, Dict[str, dict]] = {}
    runtimes: Dict[str, Dict[str, float]] = {}
    sources: Dict[str, str] = {}

    # 1) Pyramidal LK (solo CPU, immediato)
    if "lk" in methods:
        print("\n[1/3] Esecuzione baseline CPU: Pyramidal LK")
        results["lk"], runtimes["lk"], sources["lk"] = {}, {}, "measured"
        for vname in video_names:
            vid, gt_pts, gt_occ, q_txy = clips[vname]
            t0 = time.perf_counter()
            pt, pv = track_pyramidal_lk(vid, q_txy)
            dt = time.perf_counter() - t0
            m = compute_tapvid_2d_metrics(
                gt_pts, gt_occ, pt, pv, q_txy[:, 0], vid.shape[1:3], exclude_query_frame=exclude_q
            )
            results["lk"][vname] = m
            runtimes["lk"][vname] = dt
            _save_prediction(args.output_dir, "lk", vname, pt, pv, gt_pts, gt_occ, q_txy)
            print(f"  {vname:<16} AJ={m['aj']*100:5.1f}%  d_avg={m['delta_avg']*100:5.1f}%  OA={m['oa']*100:5.1f}%  ({dt:.2f}s)")

    # 2) Estrazione DINOv3 SINGOLA -> alimenta 4 baseline
    dino_methods = [m for m in ("dinov3_sim", "dinov3_proto", "lk_dinov3", "dinov3_cv") if m in methods]
    if dino_methods:
        print(f"\n[2/3] Estrazione feature DINOv3 ({args.dinov3_model}) + esecuzione: {dino_methods}")
        extractor = DINOv3FeatureExtractor(
            model_name=args.dinov3_model,
            device=args.device,
            input_size=args.dinov3_size,
            batch_size=args.dinov3_batch,
        )
        feats_by_video = {}
        extract_times = {}
        try:
            for vname in video_names:
                vid = clips[vname][0]
                t0 = time.perf_counter()
                feats_by_video[vname] = extractor.extract(
                    vname, vid, force_recompute=args.force_recompute_dinov3
                )
                extract_times[vname] = time.perf_counter() - t0
                print(f"  cache feature {vname:<16} shape={tuple(feats_by_video[vname].shape)} ({extract_times[vname]:.2f}s)")
        finally:
            extractor.unload()

        for dm in dino_methods:
            print(f"  -> {METHOD_LABELS[dm]}")
            results[dm], runtimes[dm], sources[dm] = {}, {}, "measured"
            for vname in video_names:
                vid, gt_pts, gt_occ, q_txy = clips[vname]
                feats = feats_by_video[vname]
                img_hw = vid.shape[1:3]
                t0 = time.perf_counter()
                if dm == "dinov3_sim":
                    pt, pv = track_dinov3_similarity(feats, img_hw, q_txy)
                elif dm == "dinov3_proto":
                    pt, pv = track_dinov3_prototype(feats, img_hw, q_txy)
                elif dm == "lk_dinov3":
                    pt, pv = track_lk_dinov3(vid, feats, q_txy)
                else:
                    pt, pv = track_dinov3_const_vel(feats, img_hw, q_txy)
                dt = time.perf_counter() - t0
                m = compute_tapvid_2d_metrics(
                    gt_pts, gt_occ, pt, pv, q_txy[:, 0], img_hw, exclude_query_frame=exclude_q
                )
                results[dm][vname] = m
                # Tempo totale indicativo = estrazione feature condivisa + tracking
                runtimes[dm][vname] = dt + extract_times[vname]
                _save_prediction(args.output_dir, dm, vname, pt, pv, gt_pts, gt_occ, q_txy)
                print(f"    {vname:<16} AJ={m['aj']*100:5.1f}%  d_avg={m['delta_avg']*100:5.1f}%  OA={m['oa']*100:5.1f}%  ({dt:.2f}s track)")

    # 3) CoTracker3 (scaricato subito dopo per rientrare in 4 GB VRAM)
    if "cotracker3" in methods:
        print(f"\n[3/3] Esecuzione CoTracker3 (mode={args.cotracker_mode})")
        ct = CoTracker3Wrapper(mode=args.cotracker_mode, device=args.device)
        results["cotracker3"], runtimes["cotracker3"], sources["cotracker3"] = {}, {}, "measured"
        try:
            for vname in video_names:
                vid, gt_pts, gt_occ, q_txy = clips[vname]
                t0 = time.perf_counter()
                pt, pv = ct.track(vid, q_txy)
                dt = time.perf_counter() - t0
                m = compute_tapvid_2d_metrics(
                    gt_pts, gt_occ, pt, pv, q_txy[:, 0], vid.shape[1:3], exclude_query_frame=exclude_q
                )
                results["cotracker3"][vname] = m
                runtimes["cotracker3"][vname] = dt
                _save_prediction(args.output_dir, "cotracker3", vname, pt, pv, gt_pts, gt_occ, q_txy)
                print(f"  {vname:<16} AJ={m['aj']*100:5.1f}%  d_avg={m['delta_avg']*100:5.1f}%  OA={m['oa']*100:5.1f}%  ({dt:.2f}s)")
        finally:
            ct.unload()

    # Import opzionale dei numeri Q2 gia misurati (evita di rieseguire VGGT e OpenD4RT)
    if args.use_q2_reference:
        for ref_m in ("vggt", "opend4rt"):
            ref_dict = Q2_REFERENCE_10F[ref_m]
            matched = {v: ref_dict[v] for v in video_names if v in ref_dict}
            if matched:
                results[ref_m] = matched
                runtimes[ref_m] = {}
                sources[ref_m] = "q2_ref_10f"

    # Salva JSON completo
    summary_rows = []
    for m_key, per_vid in results.items():
        aj_mean = float(np.mean([x["aj"] for x in per_vid.values()]))
        da_mean = float(np.mean([x["delta_avg"] for x in per_vid.values()]))
        oa_mean = float(np.mean([x["oa"] for x in per_vid.values()]))
        rt_vals = list(runtimes.get(m_key, {}).values())
        avg_sec = float(np.mean(rt_vals)) if rt_vals else None
        summary_rows.append(
            {
                "method": m_key,
                "label": METHOD_LABELS.get(m_key, m_key),
                "aj": aj_mean,
                "delta_avg": da_mean,
                "oa": oa_mean,
                "avg_sec": avg_sec,
                "num_videos": len(per_vid),
                "source": sources.get(m_key, "measured"),
            }
        )
    summary_rows.sort(key=lambda r: r["aj"], reverse=True)

    payload = {
        "meta": {
            "num_frames": args.num_frames,
            "exclude_query_frame": exclude_q,
            "videos": video_names,
            "dinov3_model": args.dinov3_model,
            "cotracker_mode": args.cotracker_mode,
        },
        "video_stats": video_stats,
        "summary": summary_rows,
        "per_video": results,
        "runtimes": runtimes,
    }

    json_path = args.output_dir / "metrics_all.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # CSV riepilogativo (tabella 8 metodi)
    sum_csv = args.output_dir / "metrics_summary_8methods.csv"
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "label", "AJ_pct", "delta_avg_pct", "OA_pct", "avg_sec_per_video", "num_videos", "source"])
        for r in summary_rows:
            writer.writerow([
                r["method"],
                r["label"],
                f"{r['aj']*100:.2f}",
                f"{r['delta_avg']*100:.2f}",
                f"{r['oa']*100:.2f}",
                f"{r['avg_sec']:.3f}" if r["avg_sec"] is not None else "",
                r["num_videos"],
                r["source"],
            ])

    # CSV dettaglio per video
    vid_csv = args.output_dir / "metrics_per_video.csv"
    with open(vid_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "video", "occ_rate_pct", "mean_speed_px", "AJ_pct", "delta_avg_pct", "OA_pct", "sec"])
        for m_key, per_vid in results.items():
            for vname, m in per_vid.items():
                st = video_stats.get(vname, {})
                sec = runtimes.get(m_key, {}).get(vname)
                writer.writerow([
                    METHOD_LABELS.get(m_key, m_key),
                    vname,
                    f"{st.get('occ_rate', 0.0)*100:.1f}",
                    f"{st.get('mean_speed_px', 0.0):.2f}",
                    f"{m['aj']*100:.2f}",
                    f"{m['delta_avg']*100:.2f}",
                    f"{m['oa']*100:.2f}",
                    f"{sec:.3f}" if sec is not None else "",
                ])

    print("\n=== TABELLA RIEPILOGATIVA 2D (TAP-Vid-DAVIS) ===")
    print(_format_table(summary_rows))
    print(f"\nSalvati output in: {args.output_dir}")
    print(f"  - {sum_csv.name}")
    print(f"  - {vid_csv.name}")
    print(f"  - {json_path.name}")
    print(f"  - predictions/<metodo>/<video>.npz (pronti per Sezione 3.4)")


if __name__ == "__main__":
    main()
