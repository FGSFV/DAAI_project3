from __future__ import annotations
import glob
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import wandb

PROJECT = "DAAI_project3"
ENTITY = "matteotarditi7-politecnico-di-torino"
device = "cuda" if torch.cuda.is_available() else "cpu"

EXPERIMENTS = [
    {"name": "dart_tapvid2d_sub", "model": "dart", "task": "2d", "max_videos": 8, "epochs": 3, "lr": 1e-4},
    {"name": "dart_tapvid3d_sub", "model": "dart", "task": "3d", "max_videos": 8, "epochs": 3, "lr": 1e-4},
    {"name": "vggt_tapvid2d_sub", "model": "vggt", "task": "2d", "max_videos": 8, "epochs": 3, "lr": 1e-4},
    {"name": "vggt_tapvid3d_sub", "model": "vggt", "task": "3d", "max_videos": 8, "epochs": 3, "lr": 1e-4},
]

class TapSubsetDataset(Dataset):
    def __init__(self, root_dir: str, task: str, split: str = "train", max_samples: int = 8):
        assert task in ("2d", "3d")
        folder = "tapvid_2d" if task == "2d" else "tapvid_3d"
        files = sorted(glob.glob(str(Path(root_dir) / folder / split / "*.npz")))
        self.files = files[:max_samples]
        if not self.files:
            raise FileNotFoundError(f"Nessun .npz trovato in {root_dir}/{folder}/{split}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        d = np.load(self.files[idx])
        video = torch.from_numpy(d["video"]).permute(0, 3, 1, 2).float() / 255.0
        query_pts = torch.from_numpy(d["query_pts"]).float()
        gt_tracks = torch.from_numpy(d["gt_tracks"]).float()
        vis = torch.from_numpy(d["vis"]).bool()
        return video, query_pts, gt_tracks, vis

class TrackerAdapter(nn.Module):
    def __init__(self, arch: str, task: str):
        super().__init__()
        self.arch = arch
        self.task = task
        dim = 2 if task == "2d" else 3
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(3, dim)
        # Ma scusate non deve confrontare i vari frame tra loro? Non implementa un vero modello così

    def forward(self, video, query_pts):
        # video: (B, T, C, H, W), query_pts: (B, N, ...)
        # B(numero di video nel batch), T(fotogrammi), C(3 canali colore), H, W dal video, e N(numero di punti da tracciare)
        B, T, C, H, W = video.shape
        N = query_pts.shape[1]
        feat = self.pool(video.reshape(B * T, C, H, W)).flatten(1)  # (B*T, C)
        pred = self.head(feat).reshape(B, T, 1, -1)                  # (B, T, 1, dim), 1 perchè
        return pred.expand(-1, -1, N, -1) # Come mai restituisce N volte la stessa previsione??

    # Penso che TrackerAdapter sia un placeholder, possiamo/dobbiamo cancellarlo e sostituirlo con i modelli veri?

def train_experiment(cfg: dict, data_root: str = "./subset_data", save_dir: str = "./checkpoints"):
    os.makedirs(save_dir, exist_ok=True)
    wandb.init(project=PROJECT, entity=ENTITY, name=cfg["name"], config=cfg, reinit=True)
    train_ds = TapSubsetDataset(data_root, task=cfg["task"], split="train", max_samples=cfg["max_videos"])
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
    model = TrackerAdapter(cfg["model"], cfg["task"]).to(device)
    # Così il modello è solo maxpool + head
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)

    for epoch in range(cfg["epochs"]):
        model.train()
        tr_losses = []
        for video, q_pts, gt, vis in train_loader:
            video, q_pts, gt, vis = video.to(device), q_pts.to(device), gt.to(device), vis.to(device)
            optimizer.zero_grad()
            pred = model(video, q_pts)
            loss = (torch.abs(pred - gt) * vis.unsqueeze(-1).float()).sum() / (vis.float().sum() * gt.shape[-1] + 1e-6)
            # Non dobbiamo usare una loss standard? Questa cmq ha senso, magari è quella del paper visto che consideriamo anche Adams optimizer?
            loss.backward()
            optimizer.step()
            tr_losses.append(loss.item())
        mean_loss = float(np.mean(tr_losses))
        wandb.log({"epoch": epoch, "train/loss": mean_loss})
        print(f"[{cfg['name']}] Epoch {epoch + 1}/{cfg['epochs']} | train_loss: {mean_loss:.4f}")

    ckpt_path = os.path.join(save_dir, f"{cfg['name']}.pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"Checkpoint salvato in: {ckpt_path}")
    wandb.finish()

if __name__ == "__main__":
    for cfg in EXPERIMENTS:
        train_experiment(cfg)
