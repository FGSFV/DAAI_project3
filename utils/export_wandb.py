"""Export efficiente e post-hoc di tutti i risultati (Q1-Q10) su Weights & Biases (wandb).

Vantaggi:
- ZERO riesecuzione dei modelli: legge direttamente JSON, CSV e PNG gia salvati in outputs/.
- Carica tabelle interattive wandb.Table (filtrabili e ordinabili in UI), metriche summary,
  immagini dei grafici e (opzionale) artifact compatti CSV/JSON (mai cache o dataset pesanti).
- Un run dedicato per ogni sezione presente (q2_compare, q3_q6_2d, q7_q10_3d) oppure
  raggruppati tramite --group.

Prerequisiti:
    pip install wandb
    wandb login

Esempio rapido:
    python -m utils.export_wandb --project aml-project3-point-tracking --group run-10f-12f

Esempio con artifact CSV/JSON:
    python -m utils.export_wandb --project aml-project3-point-tracking --upload-artifacts
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import wandb


def _load_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _csv_to_wandb_table(csv_path: Path) -> Optional[wandb.Table]:
    if not csv_path.exists():
        return None
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        return None
    columns = rows[0]
    data_rows = []
    for r in rows[1:]:
        parsed = []
        for cell in r:
            try:
                parsed.append(float(cell))
            except ValueError:
                parsed.append(cell)
        data_rows.append(parsed)
    clean_rows = [[None if cell == "" else cell for cell in row] for row in data_rows]
    return wandb.Table(columns=columns, data=clean_rows)


def _collect_images(folder: Path, limit: int = 20) -> Dict[str, wandb.Image]:
    imgs: Dict[str, wandb.Image] = {}
    if not folder.exists():
        return imgs
    for p in sorted(folder.glob("*.png"))[:limit]:
        imgs[f"figures/{p.stem}"] = wandb.Image(str(p), caption=p.name)
    return imgs


def _log_small_artifact(
    run: "wandb.sdk.wandb_run.Run",
    name: str,
    paths: List[Path],
) -> None:
    existing = [p for p in paths if p.exists()]
    if not existing:
        return
    art = wandb.Artifact(name=name, type="results")
    for p in existing:
        art.add_file(str(p))
    run.log_artifact(art)


def export_q2_compare(args: argparse.Namespace) -> bool:
    q2_dir = args.outputs_root / "q2_compare"
    imgs = _collect_images(q2_dir)
    if not imgs:
        print(f"[skip] Nessuna figura in {q2_dir}")
        return False

    run = wandb.init(
        project=args.project,
        entity=args.entity,
        group=args.group,
        name=f"{args.run_prefix}q1_q2_compare",
        job_type="export-q2",
        tags=args.tags + ["q1-q2", "compare"],
        mode=args.mode,
        config={"section": "Q1-Q2", "source_dir": str(q2_dir)},
    )
    assert run is not None
    try:
        wandb.log(imgs)
        print(f"[ok] Caricate {len(imgs)} figure Q1-Q2 su {run.url or 'offline'}")
    finally:
        run.finish()
    return True


def export_q3_q6_2d(args: argparse.Namespace) -> bool:
    d = args.outputs_root / "q3_q6_2d"
    payload = _load_json(d / "metrics_all.json")
    if payload is None:
        print(f"[skip] Manca {d / 'metrics_all.json'}")
        return False

    meta = payload.get("meta", {})
    summary_rows = payload.get("summary", [])
    per_video = payload.get("per_video", {})

    run = wandb.init(
        project=args.project,
        entity=args.entity,
        group=args.group,
        name=f"{args.run_prefix}q3_q6_2d_T{meta.get('num_frames', 'na')}",
        job_type="export-2d",
        tags=args.tags + ["sezione-3.3", "2d", "tapvid-davis"],
        mode=args.mode,
        config=meta,
    )
    assert run is not None
    try:
        # 1) Metriche aggregate per ciascun metodo (facili da plottare in parallelo)
        log_dict: dict = {}
        for row in summary_rows:
            m = row["method"]
            log_dict[f"summary/{m}/AJ_pct"] = round(row["aj"] * 100.0, 2)
            log_dict[f"summary/{m}/delta_avg_pct"] = round(row["delta_avg"] * 100.0, 2)
            log_dict[f"summary/{m}/OA_pct"] = round(row["oa"] * 100.0, 2)
            if row.get("avg_sec") is not None:
                log_dict[f"runtime/{m}_sec_per_video"] = round(row["avg_sec"], 3)

        if summary_rows:
            best = summary_rows[0]
            run.summary["best_method_2d"] = best["label"]
            run.summary["best_AJ_2d_pct"] = round(best["aj"] * 100.0, 2)

        # 2) Tabelle interattive CSV -> wandb.Table
        tbl_sum = _csv_to_wandb_table(d / "metrics_summary_8methods.csv")
        if tbl_sum is not None:
            log_dict["tables/summary_8methods"] = tbl_sum
        tbl_vid = _csv_to_wandb_table(d / "metrics_per_video.csv")
        if tbl_vid is not None:
            log_dict["tables/per_video_2d"] = tbl_vid

        # 3) Tabella dettagliata per video (costruita dal JSON se serve filtro per metodo)
        flat_rows = []
        stats = payload.get("video_stats", {})
        for m_key, vdict in per_video.items():
            for vname, metrics in vdict.items():
                st = stats.get(vname, {})
                flat_rows.append([
                    m_key,
                    vname,
                    round(st.get("occ_rate", 0.0) * 100.0, 1),
                    round(st.get("mean_speed_px", 0.0), 2),
                    round(metrics["aj"] * 100.0, 2),
                    round(metrics["delta_avg"] * 100.0, 2),
                    round(metrics["oa"] * 100.0, 2),
                ])
        if flat_rows:
            log_dict["tables/comparison_2d_json"] = wandb.Table(
                columns=["method", "video", "occ_rate_pct", "mean_speed_px", "AJ_pct", "delta_avg_pct", "OA_pct"],
                data=flat_rows,
            )

        # 4) Figure PNG ad alta risoluzione
        log_dict.update(_collect_images(d))
        wandb.log(log_dict)

        # 5) Artifact compatto opzionale (solo JSON/CSV, mai .pt/.npz)
        if args.upload_artifacts:
            _log_small_artifact(
                run,
                name="results-q3-q6-2d",
                paths=[d / "metrics_all.json", d / "metrics_summary_8methods.csv", d / "metrics_per_video.csv"],
            )

        print(f"[ok] Sezione 3.3 (2D) caricata su {run.url or 'offline'}")
    finally:
        run.finish()
    return True


def export_q7_q10_3d(args: argparse.Namespace) -> bool:
    d = args.outputs_root / "q7_q10_3d"
    payload = _load_json(d / "metrics_3d_all.json")
    if payload is None:
        print(f"[skip] Manca {d / 'metrics_3d_all.json'}")
        return False

    meta = payload.get("meta", {})
    summary_rows = payload.get("summary", [])
    per_glob = payload.get("global_median", {})
    per_traj = payload.get("per_trajectory", {})

    run = wandb.init(
        project=args.project,
        entity=args.entity,
        group=args.group,
        name=f"{args.run_prefix}q7_q10_3d_T{meta.get('num_frames', 'na')}_{meta.get('intrinsics_mode', 'gt')}",
        job_type="export-3d",
        tags=args.tags + ["sezione-3.4", "3d", "tapvid-3d"],
        mode=args.mode,
        config=meta,
    )
    assert run is not None
    try:
        log_dict: dict = {}
        for row in summary_rows:
            m = row["method"]
            log_dict[f"summary_3d/{m}/AJ3D_global_pct"] = round(row["aj_3d_glob"] * 100.0, 2)
            log_dict[f"summary_3d/{m}/APD3D_global_pct"] = round(row["apd_3d_glob"] * 100.0, 2)
            log_dict[f"summary_3d/{m}/OA_pct"] = round(row["oa"] * 100.0, 2)
            if row.get("aj_3d_traj") is not None:
                log_dict[f"summary_3d/{m}/AJ3D_traj_pct"] = round(row["aj_3d_traj"] * 100.0, 2)
            if row.get("median_err_m") is not None:
                log_dict[f"diagnostics_3d/{m}/median_err_m"] = round(row["median_err_m"], 4)
            if row.get("depth_absrel") is not None:
                log_dict[f"diagnostics_3d/{m}/depth_absrel"] = round(row["depth_absrel"], 4)
            if row.get("reproj_err_px") is not None:
                log_dict[f"diagnostics_3d/{m}/reproj_err_px"] = round(row["reproj_err_px"], 2)

        if summary_rows:
            best = summary_rows[0]
            run.summary["best_method_3d"] = best["label"]
            run.summary["best_AJ3D_global_pct"] = round(best["aj_3d_glob"] * 100.0, 2)

        tbl_sum = _csv_to_wandb_table(d / "metrics_3d_summary.csv")
        if tbl_sum is not None:
            log_dict["tables/summary_3d"] = tbl_sum

        clip_rows = []
        for m_key, cdict in per_glob.items():
            for cname, mg in cdict.items():
                mt = per_traj.get(m_key, {}).get(cname, {})
                clip_rows.append([
                    m_key,
                    cname,
                    round(mg["aj_3d"] * 100.0, 2),
                    round(mg["apd_3d"] * 100.0, 2),
                    round(mt["aj_3d"] * 100.0, 2) if "aj_3d" in mt else None,
                    round(mg["oa"] * 100.0, 2),
                ])
        if clip_rows:
            log_dict["tables/per_clip_3d"] = wandb.Table(
                columns=["method", "clip", "AJ3D_global_pct", "APD3D_global_pct", "AJ3D_traj_pct", "OA_pct"],
                data=clip_rows,
            )

        log_dict.update(_collect_images(d))
        wandb.log(log_dict)

        if args.upload_artifacts:
            _log_small_artifact(
                run,
                name="results-q7-q10-3d",
                paths=[d / "metrics_3d_all.json", d / "metrics_3d_summary.csv"],
            )

        print(f"[ok] Sezione 3.4 (3D) caricata su {run.url or 'offline'}")
    finally:
        run.finish()
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Carica risultati JSON/CSV/PNG su Weights & Biases")
    parser.add_argument("--project", type=str, default="aml-project3-point-tracking")
    parser.add_argument("--entity", type=str, default=None, help="Username o Team W&B (opzionale)")
    parser.add_argument("--group", type=str, default="final-report", help="Nome gruppo esperimenti su W&B")
    parser.add_argument("--run-prefix", type=str, default="", help="Prefisso opzionale per i nomi run")
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--tags", type=str, default="aml,project3", help="Tag separati da virgola")
    parser.add_argument("--mode", choices=["online", "offline", "disabled"], default="online")
    parser.add_argument("--upload-artifacts", action="store_true", help="Allega CSV/JSON come Artifact W&B leggeri")
    args = parser.parse_args()

    args.tags = [t.strip() for t in args.tags.split(",") if t.strip()]

    uploaded = 0
    if export_q2_compare(args):
        uploaded += 1
    if export_q3_q6_2d(args):
        uploaded += 1
    if export_q7_q10_3d(args):
        uploaded += 1

    if uploaded == 0:
        print("Nessun risultato trovato in outputs/. Esegui prima Q1-Q2, 3.3 o 3.4.")
    else:
        print(f"Completato: {uploaded} run esportati su W&B (progetto='{args.project}').")


if __name__ == "__main__":
    main()
