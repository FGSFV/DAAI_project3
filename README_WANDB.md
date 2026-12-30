# AML Project 3 — Export su Weights & Biases (W&B)

Questo pacchetto carica in **pochi secondi** (senza rieseguire alcun modello né usare GPU) tutti i risultati già salvati in `outputs/`:
- `outputs/q2_compare/*.png` (Q1–Q2)
- `outputs/q3_q6_2d/` (metriche, tabelle CSV e figure 2D di Q3–Q6)
- `outputs/q7_q10_3d/` (metriche, tabelle CSV e figure 3D di Q7–Q10)

## 1. Setup rapido (una volta sola)

```powershell
pip install wandb
wandb login
```
Quando te lo chiede, incolla la tua API key personale da **wandb.ai/authorize** (resta salvata in locale, non va mai su GitHub; la cartella `wandb/` è già nel tuo `.gitignore`).

## 2. Caricamento risultati

**Con script PowerShell:**
```powershell
powershell -ExecutionPolicy Bypass -File .\export_wandb.ps1 -Project "aml-project3-point-tracking" -Group "run-10f-12f" -UploadArtifacts
```

**Oppure comando diretto:**
```powershell
python -m utils.export_wandb --project aml-project3-point-tracking --group run-10f-12f --upload-artifacts
```

**Se vuoi prima fare dry-run offline (es. senza rete) e sincronizzare dopo:**
```powershell
python -m utils.export_wandb --project aml-project3-point-tracking --mode offline
wandb sync wandb/offline-run-*
```

## 3. Cosa vedrai dentro W&B

- **3 run puliti e raggruppati** (`q1_q2_compare`, `q3_q6_2d_T10`, `q7_q10_3d_T12_gt`).
- **Tabelle interattive (`wandb.Table`)** filtrabili e ordinabili: `tables/summary_8methods`, `tables/per_video_2d`, `tables/summary_3d`, `tables/per_clip_3d`.
- **Grafici scalari** per confrontare run diversi (es. 10 frame locali vs 24 frame Colab).
- **Tutte le figure PNG** già pronte da condividere nel workspace del team.
- **Artifact leggeri** (solo CSV/JSON, mai cache `.pt`/`.npy`, dataset o pesi).
