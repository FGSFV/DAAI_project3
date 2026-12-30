# AML Project 3 — Pacchetto Sezione 3.3 (Q3–Q6)

Questo archivio contiene tutti i file pronti per completare la **Sezione 3.3 (Tracking 2D)** e produrre la **tabella comparativa a 8 metodi** più i grafici per Q3–Q6.

## 1. Dove copiare i file dentro DAAI_project3

Estrai lo ZIP direttamente nella root di `DAAI_project3`. La struttura finale sarà:

```text
DAAI_project3/
├── models/
│   ├── dinov3_features.py       # Estrazione e cache float16 feature DINOv3
│   ├── baselines_2d.py          # LK, DINOv3 Sim, Prototype, LK+DINOv3, DINOv3+CV
│   └── cotracker3_tracker.py    # Wrapper CoTracker3 (offline/online, AMP)
├── utils/
│   ├── run_q3_q6_2d.py          # Benchmark unificato + salvataggio .npz per 3.4
│   └── plot_q3_q6.py            # Figure report (barre, heatmap, occlusioni, qualitative)
├── run_q3_q6.ps1                # Launcher automatico Windows PowerShell
└── README_SEZIONE_3_3.md        # Questa guida
```

## 2. Dipendenze e nota DINOv3 (Hugging Face gated)

PyTorch CUDA, OpenCV, NumPy e Matplotlib sono già installati nel tuo ambiente. Serve solo `transformers`:

```powershell
pip install transformers
```

Se il repository DINOv3 su Hugging Face richiede autenticazione:
1. Accetta la licenza su Hugging Face per `facebook/dinov3-vits16-pretrain-lvd1689m` (più leggero di ViT-B/L, ideale per **4 GB VRAM**).
2. Imposta il token solo nella sessione corrente PowerShell:

```powershell
$env:HF_TOKEN = "hf_IL_TUO_TOKEN"
```

Per un test immediato della pipeline senza token HF puoi passare un backbone pubblico compatibile:

```powershell
python -m utils.run_q3_q6_2d --methods lk,dinov3_sim,dinov3_proto,lk_dinov3,dinov3_cv --dinov3-model facebook/dinov2-small --use-q2-reference
```

*(Ricorda di specificare esplicitamente nel report quale checkpoint hai usato per i numeri finali!)*

## 3. Comandi consigliati (Locale RTX 3050 4 GB VRAM)

**Opzione A — Launcher automatico (consigliata):**
```powershell
powershell -ExecutionPolicy Bypass -File .\run_q3_q6.ps1
```

**Opzione B — Passo per passo (massimo controllo):**
```powershell
# Step 1: 5 baseline leggere + importa automaticamente i tuoi risultati Q2 di VGGT e OpenD4RT
python -m utils.run_q3_q6_2d --methods lk,dinov3_sim,dinov3_proto,lk_dinov3,dinov3_cv --num-frames 10 --use-q2-reference

# Step 2: Aggiungi CoTracker3 (online usa ancora meno VRAM di offline su clip lunghe)
python -m utils.run_q3_q6_2d --methods all --num-frames 10 --cotracker-mode online --use-q2-reference

# Step 3: Genera tutte le figure (fig1..fig5)
python -m utils.plot_q3_q6 --qual-video libby
python -m utils.plot_q3_q6 --qual-video drift-straight
```

## 4. Comandi consigliati su Google Colab (run definitivi con più frame)

```bash
pip install transformers
export HF_TOKEN="hf_IL_TUO_TOKEN"
python -m utils.run_q3_q6_2d --methods all --videos all --num-frames 24 --dinov3-model facebook/dinov3-vitb16-pretrain-lvd1689m
python -m utils.plot_q3_q6 --qual-video libby
```

## 5. Output generati in `outputs/q3_q6_2d/`

- `metrics_summary_8methods.csv`: tabella pronta per il report (8 metodi, `AJ`, `delta_avg`, `OA`, tempi).
- `metrics_per_video.csv`: dettaglio per video con `occ_rate_pct` e `mean_speed_px`.
- `metrics_all.json`: archivio completo per script successivi.
- `predictions/<metodo>/<video>.npz`: predizioni grezze salvate per essere sollevate in 3D nella **Sezione 3.4 (Q7–Q10)** senza rieseguire i tracker.
- `fig1_summary_8methods.png`: confronto a barre tra tutti gli 8 metodi.
- `fig2_heatmap_aj_by_video.png`: heatmap `AJ` video × metodo.
- `fig3_occlusion_vs_aj.png`: curve di sensibilità a occlusioni e velocità.
- `fig4_qualitative_<video>.png`: confronto visivo GT vs predizioni.
- `fig5_runtime_vs_aj.png`: trade-off accuratezza vs tempo medio per video.

## 6. Come mappare i file alle domande Q3–Q6

- **Q3 (Pyramidal LK & limiti locali):** `fig2_heatmap_aj_by_video.png` + confronto `lk` su `blackswan` vs `libby`/`parkour`.
- **Q4 (DINOv3 Similarity vs Prototype):** confronto `dinov3_sim` vs `dinov3_proto` (EMA con update selettivo ad alta confidenza per limitare il drift).
- **Q5 (Approcci ibridi LK+DINOv3 e DINOv3+Constant Velocity):** confronto `lk_dinov3` (re-detection su fallimento FB) e `dinov3_cv` (prior cinematico a raggio adattivo).
- **Q6 (Tabella completa 8 metodi incl. CoTracker3, VGGT, OpenD4RT):** `metrics_summary_8methods.csv`, `fig1_summary_8methods.png`, `fig3_occlusion_vs_aj.png`, `fig5_runtime_vs_aj.png`.
