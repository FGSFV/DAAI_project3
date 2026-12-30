"""Benchmark unificato Sezione 3.4 (Q7-Q10) — Tracking 3D su TAPVid-3D minival.

Confronta 8 metodi 3D con le stesse metriche ufficiali (3D-AJ, APD_3D, OA) sia con scaling
'global_median' sia con 'per_trajectory':
  1. Pyramidal LK -> 3D (lifting con D_t)
  2. DINOv3 Similarity -> 3D
  3. DINOv3 Prototype -> 3D
  4. LK + DINOv3 -> 3D
  5. Constant Velocity 3D (propagazione cinematica nello spazio camera X,Y,Z)
  6. CoTracker3 -> 3D
  7. VGGT -> 3D (usa models.vggt_tracker se presente, altrimenti salta con avviso)
  8. OpenD4RT nativo 3D (live oppure --use-q2-reference con i 5 risultati Q2 di pstudio)

Richiede le clip .npz in dataset/tapvid3d_minival/ (es. basketball_13/14/20/24/29).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.depth_estimator import DEFAULT_DEPTH_MODEL, DepthEstimator
from models.lifting_3d import (
    build_intrinsics,
    compute_tapvid_3d_metrics,
    lift_tracks_2d_to_3d,
    project_3d_to_2d,
    track_constant_velocity_3d,
)

METHOD_LABELS_3D = {
    "lk_3d": "Pyramidal LK -> 3D",
    "dinov3_sim_3d": "DINOv3 Sim -> 3D",
    "dinov3_proto_3d": "DINOv3 Proto -> 3D",
    "lk_dinov3_3d": "LK + DINOv3 -> 3D",
    "const_vel_3d": "Constant Velocity 3D",
    "cotracker3_3d": "CoTracker3 -> 3D",
    "vggt_3d": "VGGT -> 3D",
    "opend4rt_3d": "OpenD4RT (nativo 3D)",
}

# Risultati Q2 reali gia misurati su TAPVid-3D minival pstudio (12 frame, global_median, senza GT intrinsics)
Q2_3D_REFERENCE_12F = {
    "basketball_13": {"aj_3d": 0.000, "apd_3d": 0.001, "oa": 0.886},
    "basketball_14": {"aj_3d": 0.083, "apd_3d": 0.145, "oa": 0.660},
    "basketball_20": {"aj_3d": 0.153, "apd_3d": 0.214, "oa": 0.871},
    "basketball_24": {"aj_3d": 0.089, "apd_3d": 0.138, "oa": 0.844},
    "basketball_29": {"aj_3d": 0.081, "apd_3d": 0.130, "oa": 0.846},
}


def _decode_frames(arr: np.ndarray) -> np.ndarray:
    """Decodifica immagini JPEG in bytes oppure restituisce array RGB uint8 [T, H, W, 3]."""
    if arr.dtype == np.uint8 and arr.ndim == 4:
        return arr
    frames = []
    for raw in arr:
        buf = np.frombuffer(bytes(raw), dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError("Errore nella decodifica JPEG di un frame TAPVid-3D.")
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return np.stack(frames, axis=0)


def load_tapvid3d_clip(npz_path: Path, num_frames: int, max_points: int = 0) -> dict:
    """Carica un file .npz supportando chiavi multiple (pstudio / aria / drivetrack)."""
    data = np.load(npz_path, allow_pickle=True)
    keys = set(data.files)

    # Frame video
    if "images_jpeg_bytes" in keys:
        frames = _decode_frames(data["images_jpeg_bytes"])
    elif "video" in keys:
        frames = _decode_frames(data["video"])
    else:
        raise KeyError(f"Chiave video mancante in {npz_path.name}. Chiavi trovate: {sorted(keys)}")

    # Tracce 3D GT [T, N, 3] o [N, T, 3] -> normalizzate a [N, T, 3]
    if "tracks_XYZ" in keys:
        tracks = np.asarray(data["tracks_XYZ"], dtype=np.float32)
    elif "tracks_xyz" in keys:
        tracks = np.asarray(data["tracks_xyz"], dtype=np.float32)
    else:
        raise KeyError(f"Chiave tracks_XYZ mancante in {npz_path.name}.")

    # Visibilita GT [T, N] o [N, T] -> normalizzata a [N, T] bool
    if "visibility" in keys:
        vis = np.asarray(data["visibility"], dtype=bool)
    elif "occluded" in keys:
        vis = ~np.asarray(data["occluded"], dtype=bool)
    else:
        vis = np.ones(tracks.shape[:2], dtype=bool)

    t_len = frames.shape[0]
    if tracks.ndim == 3 and tracks.shape[0] == t_len and tracks.shape[1] != t_len:
        tracks = np.transpose(tracks, (1, 0, 2))
    if vis.ndim == 2 and vis.shape[0] == t_len and vis.shape[1] != t_len:
        vis = np.transpose(vis, (1, 0))

    # Intrinsics (fx, fy, cx, cy) se disponibili
    intrinsics = None
    if "fx_fy_cx_cy" in keys:
        intrinsics = np.asarray(data["fx_fy_cx_cy"], dtype=np.float32)
    elif "camera_intrinsics" in keys:
        intrinsics = np.asarray(data["camera_intrinsics"], dtype=np.float32)

    # Query originali (solo per riferimento, ricampionate dopo eventuale subsampling)
    queries_raw = None
    if "queries_xyt" in keys:
        queries_raw = np.asarray(data["queries_xyt"], dtype=np.float32)
    elif "query_xyt" in keys:
        queries_raw = np.asarray(data["query_xyt"], dtype=np.float32)

    # Subsampling uniforme
    if num_frames > 0 and num_frames < t_len:
        idx = np.linspace(0, t_len - 1, num_frames, dtype=int)
    else:
        idx = np.arange(t_len, dtype=int)

    frames_sub = frames[idx]
    tracks_sub = tracks[:, idx, :].copy()
    vis_sub = vis[:, idx].copy()

    # Filtra traiettorie con almeno 1 frame visibile e coordinate finite
    finite_mask = np.isfinite(tracks_sub).all(axis=-1)
    vis_sub = vis_sub & finite_mask
    valid_pts = vis_sub.any(axis=1)
    tracks_sub = tracks_sub[valid_pts]
    vis_sub = vis_sub[valid_pts]

    # Campionamento deterministico se ci sono troppi punti query (velocizza 10-30x in locale 4 GB)
    if max_points > 0 and tracks_sub.shape[0] > max_points:
        p_idx = np.linspace(0, tracks_sub.shape[0] - 1, max_points, dtype=int)
        tracks_sub = tracks_sub[p_idx]
        vis_sub = vis_sub[p_idx]

    # Query = primo frame visibile nel sottoinsieme
    t_q = np.argmax(vis_sub, axis=1).astype(np.int32)
    h, w = frames_sub.shape[1:3]
    k = build_intrinsics((h, w), intrinsics, mode="gt")
    gt_2d = project_3d_to_2d(tracks_sub, k)
    n_idx = np.arange(tracks_sub.shape[0])
    queries_txy = np.stack(
        [t_q.astype(np.float32), np.clip(gt_2d[n_idx, t_q, 0], 0, w - 1), np.clip(gt_2d[n_idx, t_q, 1], 0, h - 1)],
        axis=1,
    )

    return {
        "name": npz_path.stem,
        "frames": frames_sub,
        "gt_3d": tracks_sub,
        "gt_vis": vis_sub,
        "gt_2d": gt_2d,
        "queries_txy": queries_txy,
        "intrinsics_raw": intrinsics,
        "queries_raw": queries_raw,
    }


def _reproj_err_px(pred_3d: np.ndarray, gt_2d: np.ndarray, gt_vis: np.ndarray, intrinsics: Tuple[float, float, float, float]) -> float:
    proj = project_3d_to_2d(pred_3d, intrinsics)
    err = np.linalg.norm(proj - gt_2d, axis=-1)
    return float(np.median(err[gt_vis])) if gt_vis.any() else 0.0


def _run_vggt_all_clips(clips: List[dict], device: str) -> Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Carica models/vggt_tracker.py UNA SOLA VOLTA per tutte le clip e poi libera la VRAM."""
    try:
        from models import vggt_tracker  # type: ignore
    except Exception:
        print("  [info] models/vggt_tracker.py non trovato; salto vggt_3d.", flush=True)
        return None

    tracker = None
    out_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    try:
        if hasattr(vggt_tracker, "VGGTTracker"):
            tracker = vggt_tracker.VGGTTracker(device=device)
        elif not hasattr(vggt_tracker, "track_vggt"):
            print("  [info] models/vggt_tracker.py trovato ma API non riconosciuta; salto vggt_3d.", flush=True)
            return None

        for c in clips:
            t0 = time.perf_counter()
            frames = c["frames"]
            queries_txy = c["queries_txy"]
            if tracker is not None:
                out = tracker.track(frames, queries_txy)
            else:
                out = vggt_tracker.track_vggt(frames, queries_txy)
            tracks_2d = np.asarray(out[0], dtype=np.float32)
            vis_2d = np.asarray(out[1], dtype=bool)
            if tracks_2d.shape[0] == frames.shape[0] and tracks_2d.shape[1] == queries_txy.shape[0]:
                tracks_2d = np.transpose(tracks_2d, (1, 0, 2))
                vis_2d = np.transpose(vis_2d, (1, 0))
            out_map[c["name"]] = (tracks_2d, vis_2d)
            print(f"  vggt {c['name']:<18} ok ({time.perf_counter()-t0:.1f}s)", flush=True)
    except Exception as exc:
        print(f"  [avviso] Impossibile eseguire vggt_3d live: {exc}", flush=True)
    finally:
        if tracker is not None:
            del tracker
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out_map if out_map else None


def _run_cotracker_scaled(ct, frames: np.ndarray, queries_txy: np.ndarray, max_side: int) -> Tuple[np.ndarray, np.ndarray]:
    """Ridimensiona temporaneamente i frame per CoTracker3 se troppo grandi (salva VRAM su 4 GB)."""
    h, w = frames.shape[1:3]
    if max_side <= 0 or max(h, w) <= max_side:
        return ct.track(frames, queries_txy)

    scale = float(max_side) / float(max(h, w))
    nh = max(16, int(round(h * scale / 2.0)) * 2)
    nw = max(16, int(round(w * scale / 2.0)) * 2)
    frames_small = np.stack([cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA) for f in frames], axis=0)
    q_small = queries_txy.copy()
    q_small[:, 1] *= float(nw) / float(w)
    q_small[:, 2] *= float(nh) / float(h)
    pt_s, pv = ct.track(frames_small, q_small)
    pt = pt_s.copy()
    pt[..., 0] *= float(w) / float(nw)
    pt[..., 1] *= float(h) / float(nh)
    return pt, pv


def _parse_methods(raw: str) -> List[str]:
    if raw.strip().lower() == "all":
        return ["lk_3d", "dinov3_sim_3d", "dinov3_proto_3d", "lk_dinov3_3d", "const_vel_3d", "cotracker3_3d", "vggt_3d"]
    items = [x.strip() for x in raw.split(",") if x.strip()]
    unknown = [x for x in items if x not in METHOD_LABELS_3D]
    if unknown:
        raise ValueError(f"Metodi 3D non validi: {unknown}. Validi: {sorted(METHOD_LABELS_3D.keys())}")
    return items


def _save_pred_3d(out_dir: Path, method: str, clip_name: str, pred_3d: np.ndarray, pred_vis: np.ndarray, gt_3d: np.ndarray, gt_vis: np.ndarray) -> None:
    pdir = out_dir / "predictions_3d" / method
    pdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        pdir / f"{clip_name}.npz",
        pred_3d=pred_3d.astype(np.float32),
        pred_visible=pred_vis.astype(bool),
        gt_3d=gt_3d.astype(np.float32),
        gt_visible=gt_vis.astype(bool),
    )


def _format_table(rows: List[dict]) -> str:
    hdr = f"{'Metodo 3D':<24} | {'3D-AJ (glob)':>12} | {'APD_3D (glob)':>13} | {'3D-AJ (traj)':>12} | {'OA':>7} | {'Fonte':<12}"
    sep = "-" * len(hdr)
    out = [hdr, sep]
    for r in rows:
        aj_t = f"{r['aj_3d_traj']*100:11.1f}%" if r["aj_3d_traj"] is not None else f"{'n/d':>12}"
        out.append(
            f"{r['label']:<24} | {r['aj_3d_glob']*100:11.1f}% | {r['apd_3d_glob']*100:12.1f}% | "
            f"{aj_t} | {r['oa']*100:6.1f}% | {r['source']:<12}"
        )
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 3D Sezione 3.4 (Q7-Q10)")
    parser.add_argument("--minival-dir", type=Path, default=Path("dataset/tapvid3d_minival"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/q7_q10_3d"))
    parser.add_argument("--num-frames", type=int, default=12)
    parser.add_argument("--max-points", type=int, default=64, help="Limita query per clip in locale (0 = tutti)")
    parser.add_argument("--max-side", type=int, default=512, help="Lato max interno per CoTracker3 (0 = originale)")
    parser.add_argument("--methods", type=str, default="all")
    parser.add_argument("--skip-cotracker3", action="store_true", help="Salta CoTracker3 per run ultra-rapido")
    parser.add_argument("--skip-vggt", action="store_true", help="Salta VGGT->3D live per run ultra-rapido")
    parser.add_argument("--depth-source", choices=["depth_anything", "vggt_depth"], default="depth_anything")
    parser.add_argument("--depth-model", type=str, default=DEFAULT_DEPTH_MODEL)
    parser.add_argument("--dinov3-model", type=str, default="facebook/dinov2-with-registers-small")
    parser.add_argument("--cotracker-mode", choices=["offline", "online"], default="online")
    parser.add_argument("--intrinsics-mode", choices=["gt", "estimated"], default="gt")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--use-q2-reference", action="store_true", help="Include i 5 numeri Q2 reali di OpenD4RT su pstudio")
    parser.add_argument("--force-recompute-depth", action="store_true")
    parser.add_argument("--include-query-frame", action="store_true")
    args = parser.parse_args()

    exclude_q = not args.include_query_frame
    args.output_dir.mkdir(parents=True, exist_ok=True)
    methods = _parse_methods(args.methods)
    if args.skip_cotracker3:
        methods = [m for m in methods if m != "cotracker3_3d"]
    if args.skip_vggt:
        methods = [m for m in methods if m != "vggt_3d"]

    cuda_info = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-ONLY (lento!)"
    print(f"Device: {args.device} | CUDA attivo: {torch.cuda.is_available()} ({cuda_info})", flush=True)

    npz_files = sorted(args.minival_dir.rglob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(
            f"Nessuna clip .npz trovata in {args.minival_dir}. "
            "Inserisci i file basketball_*.npz di TAPVid-3D minival pstudio prima di lanciare la Sezione 3.4."
        )

    print(f"Trovate {len(npz_files)} clip in {args.minival_dir} (max_points={args.max_points})", flush=True)
    npz_files = [p for p in npz_files if "init_pt_cld" not in p.name]
    clips = [load_tapvid3d_clip(p, args.num_frames, max_points=args.max_points) for p in npz_files]
    for c in clips:
        t_c, h_c, w_c, _ = c["frames"].shape
        print(f"  clip {c['name']:<18} T={t_c} res={w_c}x{h_c} N={c['gt_3d'].shape[0]}", flush=True)

    # 1) Estrazione depth D_t UNA sola volta per clip (riutilizzata da tutti i lifting 2D -> 3D)
    print(f"\n[1/4] Calcolo/cache depth ({args.depth_source}: {args.depth_model})", flush=True)
    depth_est = DepthEstimator(source=args.depth_source, model_name=args.depth_model, device=args.device)
    depths_by_clip: Dict[str, np.ndarray] = {}
    try:
        for c in clips:
            t0 = time.perf_counter()
            depths_by_clip[c["name"]] = depth_est.predict_clip(c["name"], c["frames"], force_recompute=args.force_recompute_depth)
            print(f"  depth {c['name']:<18} shape={depths_by_clip[c['name']].shape} ({time.perf_counter()-t0:.2f}s)", flush=True)
    finally:
        depth_est.unload()

    # 2) Trackers 2D (riusano le implementazioni di Sezione 3.3 se presenti nella stessa repo)
    preds_2d: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    need_lk = any(m in methods for m in ("lk_3d", "lk_dinov3_3d"))
    need_dino = any(m in methods for m in ("dinov3_sim_3d", "dinov3_proto_3d", "lk_dinov3_3d", "const_vel_3d"))
    need_ct = "cotracker3_3d" in methods
    need_vggt = "vggt_3d" in methods

    if need_lk or need_dino:
        from models.baselines_2d import (
            track_dinov3_prototype,
            track_dinov3_similarity,
            track_lk_dinov3,
            track_pyramidal_lk,
        )

    if need_lk and "lk_3d" in methods:
        print("\n[2/4] Tracking 2D Pyramidal LK", flush=True)
        preds_2d["lk_3d"] = {}
        for c in clips:
            t0 = time.perf_counter()
            preds_2d["lk_3d"][c["name"]] = track_pyramidal_lk(c["frames"], c["queries_txy"])
            print(f"  lk {c['name']:<18} ({time.perf_counter()-t0:.2f}s)", flush=True)

    if need_dino:
        from models.dinov3_features import DINOv3FeatureExtractor

        print(f"\n[2/4] Estrazione feature ({args.dinov3_model}) per baseline 3D", flush=True)
        ext = DINOv3FeatureExtractor(model_name=args.dinov3_model, device=args.device)
        feats_by_clip = {}
        try:
            for c in clips:
                t0 = time.perf_counter()
                feats_by_clip[c["name"]] = ext.extract(c["name"], c["frames"])
                print(f"  feat {c['name']:<18} ({time.perf_counter()-t0:.2f}s)", flush=True)
        finally:
            ext.unload()

        for m_key in ("dinov3_sim_3d", "dinov3_proto_3d", "lk_dinov3_3d", "const_vel_3d"):
            if m_key not in methods:
                continue
            # Constant Velocity 3D parte dalle posizioni iniziali affidabili di DINOv3 Similarity
            if m_key == "const_vel_3d" and "dinov3_sim_3d" in preds_2d:
                continue
            print(f"  -> tracking {m_key}", flush=True)
            preds_2d.setdefault(m_key, {})
            for c in clips:
                t0 = time.perf_counter()
                f = feats_by_clip[c["name"]]
                hw = c["frames"].shape[1:3]
                if m_key in ("dinov3_sim_3d", "const_vel_3d"):
                    preds_2d[m_key][c["name"]] = track_dinov3_similarity(f, hw, c["queries_txy"])
                elif m_key == "dinov3_proto_3d":
                    preds_2d[m_key][c["name"]] = track_dinov3_prototype(f, hw, c["queries_txy"])
                elif m_key == "lk_dinov3_3d":
                    preds_2d[m_key][c["name"]] = track_lk_dinov3(c["frames"], f, c["queries_txy"])
                print(f"     {c['name']:<18} ({time.perf_counter()-t0:.2f}s)", flush=True)

    if need_ct:
        from models.cotracker3_tracker import CoTracker3Wrapper

        print(f"\n[3/4] Tracking 2D CoTracker3 (mode={args.cotracker_mode}, max_side={args.max_side})", flush=True)
        ct = CoTracker3Wrapper(mode=args.cotracker_mode, device=args.device)
        preds_2d["cotracker3_3d"] = {}
        try:
            for c in clips:
                t0 = time.perf_counter()
                preds_2d["cotracker3_3d"][c["name"]] = _run_cotracker_scaled(ct, c["frames"], c["queries_txy"], args.max_side)
                print(f"  cotracker3 {c['name']:<18} ({time.perf_counter()-t0:.1f}s)", flush=True)
        finally:
            ct.unload()

    if need_vggt:
        print("\n[3/4] Esecuzione VGGT -> 3D (singolo caricamento modello)", flush=True)
        vggt_res = _run_vggt_all_clips(clips, args.device)
        if vggt_res:
            preds_2d["vggt_3d"] = vggt_res

    # 3) Lifting 2D -> 3D + valutazione dual scaling (global_median e per_trajectory)
    print("\n[4/4] Lifting 2D -> 3D e valutazione TAPVid-3D")
    results_glob: Dict[str, Dict[str, dict]] = {}
    results_traj: Dict[str, Dict[str, dict]] = {}
    sources: Dict[str, str] = {}

    for m_key in methods:
        if m_key == "const_vel_3d":
            anchor_key = "dinov3_sim_3d" if "dinov3_sim_3d" in preds_2d else "const_vel_3d"
            if anchor_key not in preds_2d:
                continue
            results_glob[m_key], results_traj[m_key], sources[m_key] = {}, {}, "measured"
            for c in clips:
                k = build_intrinsics(c["frames"].shape[1:3], c["intrinsics_raw"], mode=args.intrinsics_mode)
                pt2, pv2 = preds_2d[anchor_key][c["name"]]
                anchor_3d = lift_tracks_2d_to_3d(pt2, depths_by_clip[c["name"]], k)
                p3, pv3 = track_constant_velocity_3d(anchor_3d, pv2, c["queries_txy"][:, 0])
                mg = compute_tapvid_3d_metrics(c["gt_3d"], c["gt_vis"], p3, pv3, c["queries_txy"][:, 0], scaling="global_median", exclude_query_frame=exclude_q)
                mt = compute_tapvid_3d_metrics(c["gt_3d"], c["gt_vis"], p3, pv3, c["queries_txy"][:, 0], scaling="per_trajectory", exclude_query_frame=exclude_q)
                mg["reproj_err_px"] = _reproj_err_px(p3, c["gt_2d"], c["gt_vis"], k)
                results_glob[m_key][c["name"]] = mg
                results_traj[m_key][c["name"]] = mt
                _save_pred_3d(args.output_dir, m_key, c["name"], p3, pv3, c["gt_3d"], c["gt_vis"])
            continue

        if m_key not in preds_2d:
            continue
        results_glob[m_key], results_traj[m_key], sources[m_key] = {}, {}, "measured"
        for c in clips:
            k = build_intrinsics(c["frames"].shape[1:3], c["intrinsics_raw"], mode=args.intrinsics_mode)
            pt2, pv2 = preds_2d[m_key][c["name"]]
            p3 = lift_tracks_2d_to_3d(pt2, depths_by_clip[c["name"]], k)
            mg = compute_tapvid_3d_metrics(c["gt_3d"], c["gt_vis"], p3, pv2, c["queries_txy"][:, 0], scaling="global_median", exclude_query_frame=exclude_q)
            mt = compute_tapvid_3d_metrics(c["gt_3d"], c["gt_vis"], p3, pv2, c["queries_txy"][:, 0], scaling="per_trajectory", exclude_query_frame=exclude_q)
            mg["reproj_err_px"] = float(np.median(np.linalg.norm(pt2 - c["gt_2d"], axis=-1)[c["gt_vis"]])) if c["gt_vis"].any() else 0.0
            results_glob[m_key][c["name"]] = mg
            results_traj[m_key][c["name"]] = mt
            _save_pred_3d(args.output_dir, m_key, c["name"], p3, pv2, c["gt_3d"], c["gt_vis"])

    # Import opzionale numeri Q2 reali di OpenD4RT su minival pstudio
    if args.use_q2_reference:
        matched = {c["name"]: Q2_3D_REFERENCE_12F[c["name"]] for c in clips if c["name"] in Q2_3D_REFERENCE_12F}
        if matched:
            results_glob["opend4rt_3d"] = matched
            results_traj["opend4rt_3d"] = {}
            sources["opend4rt_3d"] = "q2_ref_12f"

    summary_rows = []
    for m_key, per_g in results_glob.items():
        per_t = results_traj.get(m_key, {})
        summary_rows.append(
            {
                "method": m_key,
                "label": METHOD_LABELS_3D.get(m_key, m_key),
                "aj_3d_glob": float(np.mean([v["aj_3d"] for v in per_g.values()])),
                "apd_3d_glob": float(np.mean([v["apd_3d"] for v in per_g.values()])),
                "oa": float(np.mean([v["oa"] for v in per_g.values()])),
                "aj_3d_traj": float(np.mean([v["aj_3d"] for v in per_t.values()])) if per_t else None,
                "apd_3d_traj": float(np.mean([v["apd_3d"] for v in per_t.values()])) if per_t else None,
                "median_err_m": float(np.mean([v.get("median_err_m", 0.0) for v in per_g.values()])) if per_t else None,
                "depth_absrel": float(np.mean([v.get("depth_absrel", 0.0) for v in per_g.values()])) if per_t else None,
                "reproj_err_px": float(np.mean([v.get("reproj_err_px", 0.0) for v in per_g.values()])) if per_t else None,
                "source": sources.get(m_key, "measured"),
            }
        )
    summary_rows.sort(key=lambda r: r["aj_3d_glob"], reverse=True)

    payload = {
        "meta": {
            "clips": [c["name"] for c in clips],
            "num_frames": args.num_frames,
            "depth_source": args.depth_source,
            "depth_model": args.depth_model,
            "dinov3_model": args.dinov3_model,
            "intrinsics_mode": args.intrinsics_mode,
            "exclude_query_frame": exclude_q,
        },
        "summary": summary_rows,
        "global_median": results_glob,
        "per_trajectory": results_traj,
    }

    with open(args.output_dir / "metrics_3d_all.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    with open(args.output_dir / "metrics_3d_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "label", "AJ3D_global_pct", "APD3D_global_pct", "AJ3D_traj_pct", "APD3D_traj_pct", "OA_pct", "median_err_m", "depth_absrel", "reproj_err_px", "source"])
        for r in summary_rows:
            w.writerow([
                r["method"],
                r["label"],
                f"{r['aj_3d_glob']*100:.2f}",
                f"{r['apd_3d_glob']*100:.2f}",
                f"{r['aj_3d_traj']*100:.2f}" if r["aj_3d_traj"] is not None else "",
                f"{r['apd_3d_traj']*100:.2f}" if r["apd_3d_traj"] is not None else "",
                f"{r['oa']*100:.2f}",
                f"{r['median_err_m']:.3f}" if r["median_err_m"] is not None else "",
                f"{r['depth_absrel']:.3f}" if r["depth_absrel"] is not None else "",
                f"{r['reproj_err_px']:.2f}" if r["reproj_err_px"] is not None else "",
                r["source"],
            ])

    print("\n=== TABELLA RIEPILOGATIVA 3D (TAPVid-3D minival) ===")
    print(_format_table(summary_rows))
    print(f"\nSalvati output in: {args.output_dir}")


if __name__ == "__main__":
    main()
