"""Lifting geometrico 2D -> 3D, baseline Constant Velocity 3D e metriche ufficiali TAPVid-3D.

Contiene:
- Back-projection pinhole (u, v, z) -> (X, Y, Z) con intrinsics GT o stimati.
- Campionamento bilineare/mediano robusto della profondita attorno al punto (u, v).
- Proiezione inversa (X, Y, Z) -> (u, v) per calcolare l'errore di riproiezione 2D (Q9).
- Baseline obbligatoria 'Constant Velocity 3D' nello spazio camera (X, Y, Z).
- Metriche ufficiali TAPVid-3D: 3D-AJ, APD_3D, OA con scaling 'global_median' e 'per_trajectory'.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def sample_depth_robust(
    depth_map: np.ndarray,
    x_px: float,
    y_px: float,
    radius: int = 1,
) -> float:
    """Campiona la mediana locale della depth (riduce rumore sui bordi di occlusione)."""
    h, w = depth_map.shape
    cx = int(np.clip(round(float(x_px)), 0, w - 1))
    cy = int(np.clip(round(float(y_px)), 0, h - 1))
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    patch = depth_map[y0:y1, x0:x1]
    valid = patch[np.isfinite(patch) & (patch > 1e-4)]
    if valid.size == 0:
        return 1.0
    return float(np.median(valid))


def build_intrinsics(
    img_hw: Tuple[int, int],
    fx_fy_cx_cy: Optional[np.ndarray] = None,
    mode: str = "gt",
) -> Tuple[float, float, float, float]:
    """Restituisce (fx, fy, cx, cy) usando intrinsics GT oppure approssimazione pinhole."""
    h, w = img_hw
    if mode == "gt" and fx_fy_cx_cy is not None:
        arr = np.asarray(fx_fy_cx_cy, dtype=np.float32).reshape(-1)
        if arr.size >= 4:
            return float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])
    # Approssimazione pinhole standard senza calibrazione GT
    f_est = float(max(h, w))
    return f_est, f_est, float(w) * 0.5, float(h) * 0.5


def lift_tracks_2d_to_3d(
    tracks_2d_px: np.ndarray,
    depths: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    depth_radius: int = 1,
) -> np.ndarray:
    """Solleva tracce 2D [N, T, 2] in coordinate 3D camera [N, T, 3] tramite back-projection."""
    fx, fy, cx, cy = intrinsics
    n_pts, t_len, _ = tracks_2d_px.shape
    tracks_3d = np.zeros((n_pts, t_len, 3), dtype=np.float32)

    for i in range(n_pts):
        for t in range(t_len):
            u = float(tracks_2d_px[i, t, 0])
            v = float(tracks_2d_px[i, t, 1])
            z = sample_depth_robust(depths[t], u, v, radius=depth_radius)
            x = (u - cx) * z / max(fx, 1e-6)
            y = (v - cy) * z / max(fy, 1e-6)
            tracks_3d[i, t] = [x, y, z]
    return tracks_3d


def project_3d_to_2d(
    tracks_3d: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
) -> np.ndarray:
    """Proietta punti 3D camera [N, T, 3] nel piano immagine [N, T, 2] pixel."""
    fx, fy, cx, cy = intrinsics
    z = np.maximum(tracks_3d[..., 2], 1e-4)
    u = fx * (tracks_3d[..., 0] / z) + cx
    v = fy * (tracks_3d[..., 1] / z) + cy
    return np.stack([u, v], axis=-1).astype(np.float32)


def track_constant_velocity_3d(
    anchor_tracks_3d: np.ndarray,
    anchor_visible: np.ndarray,
    query_frames: np.ndarray,
    warmup_steps: int = 2,
    vel_momentum: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Baseline 'Constant Velocity 3D': inizializza velocita dai primi frame visibili e propaga in 3D.

    Strategia pulita per benchmark 3D:
    - Osserva le prime posizioni 3D affidabili attorno a query_t (es. t_q e t_q+1),
      oppure stima la velocita v_3d = P(t_q+1) - P(t_q).
    - Propaga linearmente P_hat(t) = P_hat(t-1) + v_3d per i frame successivi (e simmetricamente
      all'indietro se t_q > 0), indipendentemente dalle occlusioni.
    """
    n_pts, t_len, _ = anchor_tracks_3d.shape
    pred_3d = np.zeros_like(anchor_tracks_3d, dtype=np.float32)
    pred_vis = np.ones((n_pts, t_len), dtype=bool)

    for i in range(n_pts):
        tq = int(np.clip(round(float(query_frames[i])), 0, t_len - 1))
        pred_3d[i, tq] = anchor_tracks_3d[i, tq]
        pred_vis[i, tq] = True

        # Direzione avanti (+1) e indietro (-1)
        for direction in (+1, -1):
            t_indices = list(range(tq + 1, t_len)) if direction > 0 else list(range(tq - 1, -1, -1))
            if not t_indices:
                continue

            vel = np.zeros(3, dtype=np.float32)
            last_p = anchor_tracks_3d[i, tq].copy()
            obs_count = 0

            for t in t_indices:
                if obs_count < warmup_steps and bool(anchor_visible[i, t]):
                    cur_p = anchor_tracks_3d[i, t].copy()
                    step_v = cur_p - last_p
                    vel = step_v if obs_count == 0 else (vel_momentum * vel + (1.0 - vel_momentum) * step_v)
                    last_p = cur_p
                    pred_3d[i, t] = cur_p
                    pred_vis[i, t] = True
                    obs_count += 1
                else:
                    last_p = last_p + vel
                    pred_3d[i, t] = last_p
                    # Un modello puramente cinematico assume visibilita durante la propagazione
                    pred_vis[i, t] = True

    return pred_3d, pred_vis


def align_scale_3d(
    pred_3d: np.ndarray,
    gt_3d: np.ndarray,
    gt_visible: np.ndarray,
    mode: str = "global_median",
) -> Tuple[np.ndarray, float]:
    """Applica scaling metrico global_median oppure per_trajectory come in TAPVid-3D."""
    pred_scaled = pred_3d.copy().astype(np.float32)
    gt_norms = np.linalg.norm(gt_3d, axis=-1)
    pred_norms = np.linalg.norm(pred_3d, axis=-1)
    valid = gt_visible & np.isfinite(gt_norms) & np.isfinite(pred_norms) & (pred_norms > 1e-5)

    if mode == "global_median":
        if valid.any():
            ratios = gt_norms[valid] / pred_norms[valid]
            scale = float(np.median(ratios))
        else:
            scale = 1.0
        scale = float(np.clip(scale, 1e-3, 1e3))
        pred_scaled *= scale
        return pred_scaled, scale

    if mode == "per_trajectory":
        scales = []
        for i in range(pred_3d.shape[0]):
            vm = valid[i]
            if vm.any():
                sc = float(np.median(gt_norms[i, vm] / pred_norms[i, vm]))
                sc = float(np.clip(sc, 1e-3, 1e3))
            else:
                sc = 1.0
            pred_scaled[i] *= sc
            scales.append(sc)
        return pred_scaled, float(np.median(scales)) if scales else 1.0

    raise ValueError(f"Scaling mode non supportato: {mode}")


def compute_tapvid_3d_metrics(
    gt_3d: np.ndarray,
    gt_visible: np.ndarray,
    pred_3d: np.ndarray,
    pred_visible: np.ndarray,
    query_frames: np.ndarray,
    scaling: str = "global_median",
    exclude_query_frame: bool = True,
    thresholds_m: Tuple[float, ...] = (0.05, 0.1, 0.2, 0.4, 0.8),
) -> Dict[str, float]:
    """Calcola 3D-AJ, APD_3D, OA, errore 3D medio (m) e AbsRel sulla profondita z."""
    n_pts, t_len, _ = gt_3d.shape
    eval_mask = np.ones((n_pts, t_len), dtype=bool)
    if exclude_query_frame:
        for i in range(n_pts):
            tq = int(np.clip(round(float(query_frames[i])), 0, t_len - 1))
            eval_mask[i, tq] = False

    gt_vis = gt_visible.astype(bool) & eval_mask
    gt_occ = (~gt_visible.astype(bool)) & eval_mask
    pred_vis = pred_visible.astype(bool)

    pred_scaled, scale_factor = align_scale_3d(pred_3d, gt_3d, gt_vis, mode=scaling)

    oa_correct = ((pred_vis == gt_visible.astype(bool)) & eval_mask).sum()
    oa_total = max(int(eval_mask.sum()), 1)
    oa = float(oa_correct) / float(oa_total)

    dist = np.linalg.norm(pred_scaled - gt_3d, axis=-1)
    apds = []
    jaccards = []
    for thr in thresholds_m:
        within = dist <= float(thr)
        d_den = int(gt_vis.sum())
        apds.append(float((within & gt_vis).sum()) / float(d_den) if d_den > 0 else 0.0)

        tp = int((within & gt_vis & pred_vis).sum())
        fn = int((gt_vis & (~(within & pred_vis))).sum())
        fp = int((gt_occ & pred_vis).sum())
        j_den = tp + fp + fn
        jaccards.append(float(tp) / float(j_den) if j_den > 0 else 0.0)

    mean_err_m = float(np.median(dist[gt_vis])) if gt_vis.any() else 0.0
    z_gt = gt_3d[..., 2]
    z_pr = pred_scaled[..., 2]
    z_valid = gt_vis & (np.abs(z_gt) > 1e-4)
    depth_absrel = float(np.median(np.abs(z_pr[z_valid] - z_gt[z_valid]) / np.abs(z_gt[z_valid]))) if z_valid.any() else 0.0

    return {
        "aj_3d": float(np.mean(jaccards)),
        "apd_3d": float(np.mean(apds)),
        "oa": oa,
        "median_err_m": mean_err_m,
        "depth_absrel": depth_absrel,
        "scale_factor": scale_factor,
    }
