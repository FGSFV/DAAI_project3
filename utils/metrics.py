from __future__ import annotations

import numpy as np


def compute_tapvid_2d_metrics(
    gt_points: np.ndarray,
    gt_occluded: np.ndarray,
    pred_points: np.ndarray,
    pred_occluded: np.ndarray,
    exclude_query_frame: bool = True,
    thresholds: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0),
) -> dict[str, float]:
    """
    Calcola le metriche ufficiali TAP-Vid (assunte a risoluzione 256x256):
      gt_points, pred_points:     [N, T, 2] coordinate (x, y) in pixel
      gt_occluded, pred_occluded: [N, T] bool (True = occluso, False = visibile)
    """
    gt_vis = ~np.asarray(gt_occluded, dtype=bool)
    pred_vis = ~np.asarray(pred_occluded, dtype=bool)
    gt_pts = np.asarray(gt_points, dtype=np.float32)
    pred_pts = np.asarray(pred_points, dtype=np.float32)

    # Maschera valida: se exclude_query_frame=True esclude il frame 0 (frame di query)
    eval_mask = np.ones_like(gt_vis, dtype=bool)
    if exclude_query_frame and eval_mask.shape[1] > 1:
        eval_mask[:, 0] = False

    # 1. Occlusion Accuracy (OA)
    oa = float((gt_vis[eval_mask] == pred_vis[eval_mask]).mean())

    # Errore euclideo in pixel
    dist = np.linalg.norm(pred_pts - gt_pts, axis=-1)

    pts_within_list = []
    jaccard_list = []
    vis_mask = gt_vis & eval_mask
    pred_vis_eval = pred_vis & eval_mask

    for thr in thresholds:
        within = dist <= thr

        # 2. Position accuracy sui soli punti GT visibili (< delta^x)
        if vis_mask.any():
            pts_within = float(within[vis_mask].mean())
        else:
            pts_within = 0.0
        pts_within_list.append(pts_within)

        # 3. Jaccard a soglia thr
        tp = float((vis_mask & pred_vis_eval & within).sum())
        fp = float((pred_vis_eval & (~vis_mask | ~within)).sum())
        fn = float((vis_mask & (~pred_vis_eval | ~within)).sum())
        denom = tp + fp + fn
        jaccard_list.append(tp / denom if denom > 0 else 0.0)

    return {
        "AJ": 100.0 * float(np.mean(jaccard_list)),
        "delta_avg": 100.0 * float(np.mean(pts_within_list)),
        "OA": 100.0 * oa,
    }


def compute_tapvid_3d_metrics(
    gt_xyz: np.ndarray,
    gt_vis: np.ndarray,
    pred_xyz: np.ndarray,
    pred_vis: np.ndarray,
    intrinsics: np.ndarray,
    orig_size: tuple[int, int] | None = None,
    eval_size: tuple[int, int] = (256, 256),
    scaling: str = "global_median",
    thresholds_px: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0),
) -> dict[str, float]:
    """
    Calcola le metriche ufficiali TAPVid-3D (in percentuale %, coerente con Tab. 3 del paper):
      gt_xyz, pred_xyz: [T, Q, 3] in metri (o scala arbitraria prima del rescaling)
      gt_vis, pred_vis: [T, Q] bool (True = visibile)
      intrinsics:       [fx, fy, cx, cy] oppure matrice 3x3
    """
    gt_p = np.asarray(gt_xyz, dtype=np.float32).copy()
    pr_p = np.asarray(pred_xyz, dtype=np.float32).copy()
    gt_v = np.asarray(gt_vis, dtype=bool)
    pr_v = np.asarray(pred_vis, dtype=bool)

    intr = np.asarray(intrinsics, dtype=np.float32)
    fx = float(intr[0, 0] if intr.ndim == 2 else intr[0])
    if orig_size is not None:
        _, orig_w = orig_size
        fx = fx * (eval_size[1] / orig_w)

    # Allineamento di scala (scale ambiguity)
    eps = 1e-6
    gt_norm = np.linalg.norm(gt_p, axis=-1)
    pr_norm = np.linalg.norm(pr_p, axis=-1)

    if scaling == "global_median":
        valid = gt_v & pr_v & (pr_norm > eps) & (gt_norm > eps)
        if valid.any():
            scale = float(np.median(gt_norm[valid] / pr_norm[valid]))
            pr_p *= scale
    elif scaling == "per_trajectory":
        for q in range(gt_p.shape[1]):
            idx = np.where(gt_v[:, q] & (pr_norm[:, q] > eps) & (gt_norm[:, q] > eps))[0]
            if len(idx) > 0:
                t0 = idx[0]
                pr_p[:, q, :] *= gt_norm[t0, q] / pr_norm[t0, q]
    else:
        raise ValueError(f"scaling non supportato: {scaling}")

    # OA
    oa = float((gt_v == pr_v).mean())

    # Distanza 3D e profondità GT
    dist_3d = np.linalg.norm(pr_p - gt_p, axis=-1)
    z_gt = np.maximum(np.abs(gt_p[..., 2]), eps)

    apd_list = []
    aj_list = []
    for delta_2d in thresholds_px:
        thr_3d = z_gt * (delta_2d / max(fx, eps))
        within = dist_3d < thr_3d

        apd = float(within[gt_v].mean()) if gt_v.any() else 0.0
        apd_list.append(apd)

        tp = float((gt_v & pr_v & within).sum())
        fp = float((pr_v & (~gt_v | ~within)).sum())
        fn = float((gt_v & (~pr_v | ~within)).sum())
        denom = tp + fp + fn
        aj_list.append(tp / denom if denom > 0 else 0.0)

    return {
        "3D_AJ": 100.0 * float(np.mean(aj_list)),
        "APD_3D": 100.0 * float(np.mean(apd_list)),
        "OA": 100.0 * oa,
    }