from __future__ import annotations
import os
import shutil
import torch
from torchvision.datasets import ImageFolder
import torchvision.transforms as T

def prepare_val_split(val_dir='dataset/tiny-imagenet-200/val', sorted_val_dir='dataset/tiny-imagenet-200/val_sorted'):
    """Gestisce la cartella val sia se è già divisa in 200 classi sia se ha ancora val/images."""
    images_dir = os.path.join(val_dir, 'images')
    annotations_file = os.path.join(val_dir, 'val_annotations.txt')

    # Caso 1: sul tuo PC locale, dove val/ ha già le 200 cartelle delle classi e images/ non c'è più
    if not os.path.exists(images_dir) and len([d for d in os.listdir(val_dir) if os.path.isdir(os.path.join(val_dir, d))]) == 200:
        return val_dir

    # Caso 2: su Colab (dataset appena scaricato), crea val_sorted senza toccare val/images
    if os.path.exists(sorted_val_dir) and len(os.listdir(sorted_val_dir)) == 200:
        return sorted_val_dir

    if os.path.exists(images_dir) and os.path.exists(annotations_file):
        os.makedirs(sorted_val_dir, exist_ok=True)
        with open(annotations_file) as f:
            for line in f:
                fn, cls, *_ = line.split('\t')
                src_path = os.path.join(images_dir, fn)
                cls_dir = os.path.join(sorted_val_dir, cls)
                dst_path = os.path.join(cls_dir, fn)
                if os.path.exists(src_path) and not os.path.exists(dst_path):
                    os.makedirs(cls_dir, exist_ok=True)
                    shutil.copyfile(src_path, dst_path)

    return sorted_val_dir

def get_dataloaders(data_root='dataset/tiny-imagenet-200', batch_size=32, num_workers=2):
    val_dir = os.path.join(data_root, 'val')
    sorted_val_dir = os.path.join(data_root, 'val_sorted')
    actual_val_dir = prepare_val_split(val_dir, sorted_val_dir)

    train_transform = T.Compose([
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = ImageFolder(root=os.path.join(data_root, 'train'), transform=train_transform)
    val_dataset = ImageFolder(root=actual_val_dir, transform=val_transform)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, val_loader, train_dataset.classes