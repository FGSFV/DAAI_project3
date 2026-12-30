"""5 baseline 2D obbligatorie (Sezione 3.3, Q3-Q6) di AML Project 3.

Metodi inclusi:
1. Pyramidal LK (Lucas-Kanade bidirezionale con forward-backward consistency check).
2. DINOv3 Similarity (matching coseno denso verso il descrittore di query).
3. DINOv3 Prototype (EMA online del descrittore aggiornata solo ad alta confidenza).
4. LK + DINOv3 (ibrido: LK a passo corto + ri-rilevazione globale DINOv3 su fallimento/occlusione).
5. DINOv3 + Constant Velocity (mappa di similarita DINOv3 + prior gaussiano a velocita costante).

Convenzione unificata di ingresso/uscita:
- frames_rgb: np.ndarray [T, H, W, 3] uint8 (RGB)
- queries_txy: np.ndarray [N, 3] float32 con ordine (t_q, x_px, y_px)
- output: (pred_tracks [N, T, 2] float32 pixel (x, y), pred_visible [N, T] bool)
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from models.dinov3_features import (
    cosine_similarity_map,
    gaussian_prior_map,
    refine_peak_subpixel,
    sample_descriptor,
)


def _to_gray(frames_rgb: np.ndarray) -> np.ndarray:
    return np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames_rgb], axis=0)


def _lk_step(
    gray_a: np.ndarray,
    gray_b: np.ndarray,
    xy_a: Tuple[float, float],
    win_size: Tuple[int, int] = (21, 21),
    max_level: int = 3,
    fb_thresh_px: float = 2.5,
) -> Tuple[Tuple[float, float], bool, float]:
    """Singolo passo LK con controllo di consistenza forward-backward."""
    lk_params = dict(
        winSize=win_size,
        maxLevel=max_level,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    h, w = gray_a.shape
    p0 = np.array([[[xy_a[0], xy_a[1]]]], dtype=np.float32)

    p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, p0, None, **lk_params)
    if st_fwd is None or int(st_fwd[0, 0]) != 1:
        return xy_a, False, float("inf")

    nx, ny = float(p1[0, 0, 0]), float(p1[0, 0, 1])
    if nx < 0.0 or nx > w - 1 or ny < 0.0 or ny > h - 1:
        return (float(np.clip(nx, 0.0, w - 1)), float(np.clip(ny, 0.0, h - 1))), False, float("inf")

    p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(gray_b, gray_a, p1, None, **lk_params)
    if st_bwd is None or int(st_bwd[0, 0]) != 1:
        return (nx, ny), False, float("inf")

    fb_err = float(np.linalg.norm(p0_back[0, 0] - p0[0, 0]))
    ok = fb_err <= fb_thresh_px
    return (nx, ny), ok, fb_err


def track_pyramidal_lk(
    frames_rgb: np.ndarray,
    queries_txy: np.ndarray,
    win_size: Tuple[int, int] = (21, 21),
    max_level: int = 3,
    fb_thresh_px: float = 2.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Baseline 1: Pyramidal Lucas-Kanade bidirezionale con FB check."""
    t_len, h, w, _ = frames_rgb.shape
    n_pts = queries_txy.shape[0]
    grays = _to_gray(frames_rgb)

    pred_tracks = np.zeros((n_pts, t_len, 2), dtype=np.float32)
    pred_vis = np.zeros((n_pts, t_len), dtype=bool)

    for i in range(n_pts):
        tq = int(np.clip(round(float(queries_txy[i, 0])), 0, t_len - 1))
        xq = float(np.clip(queries_txy[i, 1], 0.0, w - 1))
        yq = float(np.clip(queries_txy[i, 2], 0.0, h - 1))

        pred_tracks[i, tq] = [xq, yq]
        pred_vis[i, tq] = True

        # Passata in avanti
        cur_xy = (xq, yq)
        alive = True
        for t in range(tq + 1, t_len):
            if not alive:
                pred_tracks[i, t] = cur_xy
                pred_vis[i, t] = False
                continue
            nxt_xy, ok, _ = _lk_step(
                grays[t - 1], grays[t], cur_xy, win_size, max_level, fb_thresh_px
            )
            cur_xy = nxt_xy
            pred_tracks[i, t] = cur_xy
            pred_vis[i, t] = ok
            if not ok:
                alive = False

        # Passata all'indietro (per query_t > 0)
        cur_xy = (xq, yq)
        alive = True
        for t in range(tq - 1, -1, -1):
            if not alive:
                pred_tracks[i, t] = cur_xy
                pred_vis[i, t] = False
                continue
            nxt_xy, ok, _ = _lk_step(
                grays[t + 1], grays[t], cur_xy, win_size, max_level, fb_thresh_px
            )
            cur_xy = nxt_xy
            pred_tracks[i, t] = cur_xy
            pred_vis[i, t] = ok
            if not ok:
                alive = False

    return pred_tracks, pred_vis


def track_dinov3_similarity(
    feats: torch.Tensor,
    img_hw: Tuple[int, int],
    queries_txy: np.ndarray,
    occ_threshold: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray]:
    """Baseline 2: matching coseno indipendente tra query descriptor e ogni frame."""
    t_len = feats.shape[0]
    n_pts = queries_txy.shape[0]
    h, w = img_hw

    pred_tracks = np.zeros((n_pts, t_len, 2), dtype=np.float32)
    pred_vis = np.zeros((n_pts, t_len), dtype=bool)

    for i in range(n_pts):
        tq = int(np.clip(round(float(queries_txy[i, 0])), 0, t_len - 1))
        xq = float(np.clip(queries_txy[i, 1], 0.0, w - 1))
        yq = float(np.clip(queries_txy[i, 2], 0.0, h - 1))

        q_desc = sample_descriptor(feats[tq], xq, yq, img_hw)
        pred_tracks[i, tq] = [xq, yq]
        pred_vis[i, tq] = True

        for t in range(t_len):
            if t == tq:
                continue
            sim_map = cosine_similarity_map(q_desc, feats[t])
            px, py, peak = refine_peak_subpixel(sim_map, img_hw)
            pred_tracks[i, t] = [px, py]
            pred_vis[i, t] = peak >= occ_threshold

    return pred_tracks, pred_vis


def track_dinov3_prototype(
    feats: torch.Tensor,
    img_hw: Tuple[int, int],
    queries_txy: np.ndarray,
    occ_threshold: float = 0.45,
    update_threshold: float = 0.62,
    ema_alpha: float = 0.15,
    anchor_weight: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Baseline 3: DINOv3 con prototipo EMA aggiornato solo su match affidabili."""
    t_len = feats.shape[0]
    n_pts = queries_txy.shape[0]
    h, w = img_hw

    pred_tracks = np.zeros((n_pts, t_len, 2), dtype=np.float32)
    pred_vis = np.zeros((n_pts, t_len), dtype=bool)

    for i in range(n_pts):
        tq = int(np.clip(round(float(queries_txy[i, 0])), 0, t_len - 1))
        xq = float(np.clip(queries_txy[i, 1], 0.0, w - 1))
        yq = float(np.clip(queries_txy[i, 2], 0.0, h - 1))

        q_anchor = sample_descriptor(feats[tq], xq, yq, img_hw)
        pred_tracks[i, tq] = [xq, yq]
        pred_vis[i, tq] = True

        for direction in (+1, -1):
            proto = q_anchor.clone()
            t_range = range(tq + 1, t_len) if direction > 0 else range(tq - 1, -1, -1)
            for t in t_range:
                sim_proto = cosine_similarity_map(proto, feats[t])
                sim_anchor = cosine_similarity_map(q_anchor, feats[t])
                score_map = (1.0 - anchor_weight) * sim_proto + anchor_weight * sim_anchor

                px, py, peak = refine_peak_subpixel(score_map, img_hw)
                pred_tracks[i, t] = [px, py]
                is_vis = peak >= occ_threshold
                pred_vis[i, t] = is_vis

                if peak >= update_threshold:
                    obs_desc = sample_descriptor(feats[t], px, py, img_hw)
                    proto = F.normalize((1.0 - ema_alpha) * proto + ema_alpha * obs_desc, p=2, dim=0)

    return pred_tracks, pred_vis


def track_lk_dinov3(
    frames_rgb: np.ndarray,
    feats: torch.Tensor,
    queries_txy: np.ndarray,
    win_size: Tuple[int, int] = (21, 21),
    max_level: int = 3,
    fb_thresh_px: float = 2.5,
    sim_verify_thresh: float = 0.50,
    redetect_thresh: float = 0.52,
) -> Tuple[np.ndarray, np.ndarray]:
    """Baseline 4: Ibrido LK + DINOv3 (propagazione LK, verifica e re-detection DINOv3)."""
    t_len, h, w, _ = frames_rgb.shape
    img_hw = (h, w)
    n_pts = queries_txy.shape[0]
    grays = _to_gray(frames_rgb)

    pred_tracks = np.zeros((n_pts, t_len, 2), dtype=np.float32)
    pred_vis = np.zeros((n_pts, t_len), dtype=bool)

    for i in range(n_pts):
        tq = int(np.clip(round(float(queries_txy[i, 0])), 0, t_len - 1))
        xq = float(np.clip(queries_txy[i, 1], 0.0, w - 1))
        yq = float(np.clip(queries_txy[i, 2], 0.0, h - 1))

        q_desc = sample_descriptor(feats[tq], xq, yq, img_hw)
        pred_tracks[i, tq] = [xq, yq]
        pred_vis[i, tq] = True

        for direction in (+1, -1):
            cur_xy = (xq, yq)
            cur_vis = True
            t_range = range(tq + 1, t_len) if direction > 0 else range(tq - 1, -1, -1)
            for t in t_range:
                t_prev = t - direction
                used_lk = False

                if cur_vis:
                    nxt_xy, ok_fb, _ = _lk_step(
                        grays[t_prev], grays[t], cur_xy, win_size, max_level, fb_thresh_px
                    )
                    if ok_fb:
                        cand_desc = sample_descriptor(feats[t], nxt_xy[0], nxt_xy[1], img_hw)
                        sim_val = float(torch.dot(q_desc, cand_desc).item())
                        if sim_val >= sim_verify_thresh:
                            cur_xy = nxt_xy
                            cur_vis = True
                            used_lk = True

                if not used_lk:
                    # Re-detection globale tramite DINOv3 per recuperare da occlusioni/salti
                    sim_map = cosine_similarity_map(q_desc, feats[t])
                    rx, ry, peak = refine_peak_subpixel(sim_map, img_hw)
                    cur_xy = (rx, ry)
                    cur_vis = peak >= redetect_thresh

                pred_tracks[i, t] = cur_xy
                pred_vis[i, t] = cur_vis

    return pred_tracks, pred_vis


def track_dinov3_const_vel(
    feats: torch.Tensor,
    img_hw: Tuple[int, int],
    queries_txy: np.ndarray,
    occ_threshold: float = 0.45,
    prior_weight: float = 0.35,
    base_sigma_frac: float = 0.12,
    lost_sigma_growth: float = 0.08,
    vel_momentum: float = 0.60,
) -> Tuple[np.ndarray, np.ndarray]:
    """Baseline 5: DINOv3 + prior cinematico a velocita costante con raggio adattivo."""
    t_len = feats.shape[0]
    n_pts = queries_txy.shape[0]
    h, w = img_hw
    diag = float(np.hypot(h, w))
    base_sigma = base_sigma_frac * diag

    pred_tracks = np.zeros((n_pts, t_len, 2), dtype=np.float32)
    pred_vis = np.zeros((n_pts, t_len), dtype=bool)

    for i in range(n_pts):
        tq = int(np.clip(round(float(queries_txy[i, 0])), 0, t_len - 1))
        xq = float(np.clip(queries_txy[i, 1], 0.0, w - 1))
        yq = float(np.clip(queries_txy[i, 2], 0.0, h - 1))

        q_desc = sample_descriptor(feats[tq], xq, yq, img_hw)
        pred_tracks[i, tq] = [xq, yq]
        pred_vis[i, tq] = True

        for direction in (+1, -1):
            last_xy = np.array([xq, yq], dtype=np.float32)
            vel = np.array([0.0, 0.0], dtype=np.float32)
            missed_steps = 0

            t_range = range(tq + 1, t_len) if direction > 0 else range(tq - 1, -1, -1)
            for t in t_range:
                pred_xy = last_xy + vel
                pred_xy_clamped = (
                    float(np.clip(pred_xy[0], 0.0, w - 1)),
                    float(np.clip(pred_xy[1], 0.0, h - 1)),
                )

                sim_map = cosine_similarity_map(q_desc, feats[t])
                sigma = base_sigma + missed_steps * (lost_sigma_growth * diag)
                prior = gaussian_prior_map(sim_map.shape, pred_xy_clamped, img_hw, sigma)

                # Combina similarita visiva e prior di moto (mantiene soglia visibilita su sim_map puro)
                combined = sim_map + prior_weight * prior
                px, py, _ = refine_peak_subpixel(combined, img_hw)

                # Visibilita valutata sulla vera similarita coseno nel picco scelto
                picked_desc = sample_descriptor(feats[t], px, py, img_hw)
                true_sim = float(torch.dot(q_desc, picked_desc).item())
                is_vis = true_sim >= occ_threshold

                pred_tracks[i, t] = [px, py]
                pred_vis[i, t] = is_vis

                if is_vis:
                    obs_xy = np.array([px, py], dtype=np.float32)
                    step_v = obs_xy - last_xy
                    vel = vel_momentum * vel + (1.0 - vel_momentum) * step_v
                    last_xy = obs_xy
                    missed_steps = 0
                else:
                    # Smorza velocita e amplia ricerca finche il punto non riappare
                    vel = vel * 0.5
                    missed_steps += 1

    return pred_tracks, pred_vis
