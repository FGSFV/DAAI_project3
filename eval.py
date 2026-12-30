from __future__ import annotations
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
import wandb

from train import PROJECT, ENTITY, EXPERIMENTS, TapSubsetDataset, TrackerAdapter, device


def compute_metrics(pred: torch.Tensor, gt: torch.Tensor, vis: torch.Tensor, threshold: float = 0.05):
    diff = torch.linalg.norm(pred - gt, dim=-1)
    epe = (diff * vis.float()).sum() / (vis.float().sum() + 1e-6)
    acc = ((diff < threshold) & vis).float().sum() / (vis.float().sum() + 1e-6)
    return epe, acc
# Di tutte queste belle metriche dobbiamo capire quali siano veramente importanti o se dobbiamo calcolarne altre


def eval_experiment(cfg: dict, data_root: str = "./subset_data", ckpt_dir: str = "./checkpoints"):
    run_name = f"{cfg['name']}_eval"
    wandb.init(
        project=PROJECT,
        entity=ENTITY,
        name=run_name,
        config=cfg,
        reinit="finish_previous",
    )

    val_ds = TapSubsetDataset(
        data_root,
        task=cfg["task"],
        split="val",
        max_samples=max(2, cfg["max_videos"] // 2),
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    model = TrackerAdapter(cfg["model"], cfg["task"]).to(device)
    ckpt_path = os.path.join(ckpt_dir, f"{cfg['name']}.pt")
    if os.path.exists(ckpt_path):
        state_dict = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"Caricato checkpoint: {ckpt_path}")
    else:
        print(f"Attenzione: checkpoint {ckpt_path} non trovato, valuto pesi non addestrati.")

    model.eval()
    val_epes, val_accs = [], []
    with torch.no_grad():
        for video, q_pts, gt, vis in val_loader:
            video, q_pts, gt, vis = video.to(device), q_pts.to(device), gt.to(device), vis.to(device)
            pred = model(video, q_pts)
            epe, acc = compute_metrics(pred, gt, vis)
            val_epes.append(epe.item())
            val_accs.append(acc.item())

    final_epe = float(np.mean(val_epes))
    final_acc = float(np.mean(val_accs))
    print(f"[{cfg['name']}] val_epe_{cfg['task']}: {final_epe:.4f} | val_acc_{cfg['task']}: {final_acc:.4f}")

    wandb.log({
        f"final_val_epe_{cfg['task']}": final_epe,
        f"final_val_acc_{cfg['task']}": final_acc,
    })
    wandb.finish()
    return final_epe, final_acc


if __name__ == "__main__":
    for cfg in EXPERIMENTS:
        eval_experiment(cfg)
