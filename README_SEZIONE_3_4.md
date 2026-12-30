# AML Project 3 — Pacchetto Sezione 3.4 (Q7–Q10, Tracking 3D)

Questo archivio completa la **Sezione 3.4 (Tracking 3D su TAPVid-3D minival)** sollevando le tracce 2D in 3D tramite **back-projection** con mappe di profondità `D_t`, aggiungendo la baseline **Constant Velocity 3D**, **VGGT → 3D** e il confronto diretto con **OpenD4RT nativo**.

## 1. Prerequisiti e struttura dentro DAAI_project3

Estrai questo ZIP nella root di `DAAI_project3` (insieme ai file della Sezione 3.3 già estratti: `baselines_2d.py`, `dinov3_features.py`, `cotracker3_tracker.py`). Assicurati che in `dataset/tapvid3d_minival/` siano presenti le 5 clip `basketball_*.npz`.

```text
DAAI_project3/
├── models/
│   ├── depth_estimator.py       # Depth D_t (Depth Anything V2/3 oppure VGGT depth_head) + cache fp16
│   └── lifting_3d.py            # Back-projection, Constant Velocity 3D, metriche TAPVid-3D
├── utils/
│   ├── run_q7_q10_3d.py         # Benchmark 3D completo (global_median + per_trajectory)
│   └── plot_q7_q10.py           # 5 figure 2D/3D per Q7-Q10
├── run_q7_q10.ps1               # Launcher automatico PowerShell
└── README_SEZIONE_3_4.md        # Questa guida
```

## 2. Comandi PowerShell (Locale RTX 3050 4 GB VRAM)

**Opzione A — Launcher automatico (consigliata):**
```powershell
powershell -ExecutionPolicy Bypass -File .\run_q7_q10.ps1
```

**Opzione B — Passo-passo:**
```powershell
# Run completo con intrinsics GT + Depth Anything V2 Small (pubblico, zero token)
python -m utils.run_q7_q10_3d --num-frames 12 --depth-source depth_anything --depth-model depth-anything/Depth-Anything-V2-Small-hf --dinov3-model facebook/dinov2-with-registers-small --intrinsics-mode gt --use-q2-reference

# Ablation senza GT intrinsics (per confrontare ad armi pari con OpenD4RT di Q2)
python -m utils.run_q7_q10_3d --num-frames 12 --depth-source depth_anything --intrinsics-mode estimated --use-q2-reference

# Genera tutti i 5 grafici 2D/3D
python -m utils.plot_q7_q10 --clip basketball_20
```

**Opzione C — Usare la depth interna di VGGT (`D_t`)** *(se `vggt` è installato in `..\vggt`)*:
```powershell
python -m utils.run_q7_q10_3d --num-frames 12 --depth-source vggt_depth --intrinsics-mode gt --use-q2-reference
```

## 3. Output generati in `outputs/q7_q10_3d/`

- `metrics_3d_summary.csv`: tabella finale con **3D-AJ**, **APD_3D**, **OA** (sia `global_median` sia `per_trajectory`), `median_err_m`, `depth_absrel` e `reproj_err_px`.
- `metrics_3d_all.json`: archivio completo per clip e metodo.
- `predictions_3d/<metodo>/<clip>.npz`: traiettorie 3D predette e GT pronte per eventuali analisi extra.
- `fig1_summary_3d_methods.png`: barre comparative su tutti i metodi 3D.
- `fig2_scaling_gap_global_vs_traj.png`: divario tra `global_median` e `per_trajectory`.
- `fig3_heatmap_3daj_by_clip.png`: heatmap `3D-AJ` metodo × clip.
- `fig4_2d_vs_3d_error.png`: diagnosi errore 2D vs errore Depth rispetto all'errore 3D finale.
- `fig5_trajectories_3d_<clip>.png`: traiettorie 3D sovrapposte al GT.

## 4. Mappa alle domande Q7–Q10

- **Q7 (Lifting 2D→3D & VGGT→3D):** `metrics_3d_summary.csv` + `fig1_summary_3d_methods.png`.
- **Q8 (5 baseline 3D incl. Constant Velocity 3D & scaling):** confronto `const_vel_3d` con i metodi lifting e divario `global_median` vs `per_trajectory` in `fig2_scaling_gap_global_vs_traj.png`.
- **Q9 (Origine errore: tracking 2D vs stima depth vs intrinsics):** `fig4_2d_vs_3d_error.png` + ablation `--intrinsics-mode gt` vs `estimated`.
- **Q10 (Confronto globale 3D con OpenD4RT nativo):** `fig3_heatmap_3daj_by_clip.png` + `fig5_trajectories_3d_basketball_20.png`.
