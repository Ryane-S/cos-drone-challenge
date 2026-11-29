"""
Loader du dataset Cityscapes. (Inspiré de : https://github.com/JCruan519/VM-UNet/blob/main/datasets/dataset.py)
"""
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from dataset_loaders.utils import read_mask, support_classes


class CityscapesDataset(Dataset):
    """
    Charge les paires (image, masque) du dataset Cityscapes synthétique.

    Mode entraînement (défaut) : retourne (image, label) via `transform`.

    Mode évaluation (evaluation=True) : retourne (image, cible, info).
    - image : tenseur CHW float32 dans [0, 1], redimensionné à img_size ;
    - cible : masque laser binaire (H, W) bool, redimensionné au plus proche voisin ;
    - info : dict avec sample_id, classes support (calculées à la résolution
      native), tailles, métadonnées aplaties et chemin de l'image.
    """
    def __init__(
        self,
        data_path,
        split="train",
        transform=None,
        evaluation=False,
        img_size=None,
        original_mask_encoding="trainid",
        limit=None,
    ):
        super().__init__()
        self.split = split
        self.transform = transform
        self.evaluation = evaluation
        self.img_size = img_size  # (H, W)
        self.original_mask_encoding = original_mask_encoding

        if evaluation and (img_size is None or min(img_size) <= 0):
            raise ValueError("img_size = (H, W) positif est requis en évaluation.")

        self.data_path = Path(data_path)
        self.images_dir = self.data_path / "laser" / split

        images_paths = sorted(self.images_dir.glob("**/laser.png"))
        if not images_paths:
            raise FileNotFoundError(f"Aucune image dans {self.images_dir}")

        if limit is not None:
            if limit < 1:
                raise ValueError("limit doit être >= 1 ou None.")
            images_paths = images_paths[:limit]

        # Fichiers nécessaires selon le mode.
        mask_name = "laser_mask_alone.png" if evaluation else "laser_mask.png"
        extra = ("original_mask.png", "metadata.json", "class.txt") if evaluation else ()

        self.data = []
        missing = []
        for img_path in images_paths:
            mask_path = img_path.parent / mask_name
            required = [mask_path, *(img_path.parent / name for name in extra)]
            absent = [str(path) for path in required if not path.exists()]
            if absent:
                missing.extend(absent)
                continue
            self.data.append((img_path, mask_path))

        if missing:
            raise FileNotFoundError(f"{len(missing)} fichier(s) manquant(s), ex: {missing[0]}")

        print(f"[CityscapesDataset] split={split} -> {len(self.data)} paires")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img_path, mask_path = self.data[index]

        if self.evaluation:
            return self._load_evaluation_sample(img_path, mask_path)

        img = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path))

        sample = {"image": img, "label": mask}
        if self.transform is not None:
            sample = self.transform(sample)

        return sample["image"], sample["label"]

    def _load_evaluation_sample(self, img_path, mask_path):
        folder = img_path.parent
        native_target = read_mask(mask_path, binary=True)
        original_mask = read_mask(folder / "original_mask.png")

        supports = support_classes(
            original_mask, native_target, self.original_mask_encoding
        )

        height, width = self.img_size
        size = (width, height)  # PIL attend (W, H)

        with Image.open(img_path) as image:
            image = image.convert("RGB")
            native_width, native_height = image.size

            if native_target.shape != (native_height, native_width):
                raise ValueError(f"{folder} : l'image et le masque sont désalignés.")

            image_array = np.asarray(
                image.resize(size, Image.Resampling.BICUBIC)
            ).copy()

        target = np.asarray(
            Image.fromarray(native_target.astype(np.uint8)).resize(
                size, Image.Resampling.NEAREST
            )
        ).astype(bool)

        metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        # Aplatit les dictionnaires, mais conserve les listes dans une seule cellule.
        flat_metadata = (
            pd.json_normalize(metadata, sep=".").iloc[0].to_dict() if metadata else {}
        )

        info = {
            "sample_id": folder.relative_to(self.images_dir).as_posix(),
            "support_classes": supports,
            "class_txt": (folder / "class.txt").read_text(encoding="utf-8").strip(),
            "native_width": native_width,
            "native_height": native_height,
            "eval_width": width,
            "eval_height": height,
            "gt_pixels_native": int(native_target.sum()),
            "gt_pixels": int(target.sum()),
            "gt_disappeared_after_resize": bool(native_target.any() and not target.any()),
            **{f"meta.{key}": value for key, value in flat_metadata.items()},
            "image_path": str(img_path),
        }

        tensor = torch.from_numpy(image_array).permute(2, 0, 1).float() / 255
        return tensor, target, info
    

class CityscapesGenerator:
    """
    Generateur unique, mode train (augmenté) ou val (déterministe).

    Prend un dict {"image": HWC uint8, "label": HW uint8} et retourne
    {"image": CHW float32 [0,1], "label": HW int64}.
    """

    def __init__(self, output_size=(512, 1024), train=True):
        self.output_size = output_size  # (H, W)
        self.train = train

    def __call__(self, sample):
        image, mask = sample["image"], sample["label"]

        # Augmentations aléatoires (uniquement en train)
        # if self.train:
        #     r = random.random()
        #     if r > 0.5:
        #         image, mask = random_rot_flip(image, mask)
        #     elif r > 0.25:
        #         image, mask = random_rotate(image, mask)

        # Resize
        h, w = image.shape[:2]
        th, tw = self.output_size
        if (h, w) != (th, tw):
            image = cv2.resize(image, (tw, th), interpolation=cv2.INTER_CUBIC)
            mask  = cv2.resize(mask,  (tw, th), interpolation=cv2.INTER_NEAREST)

        # Conversion tenseurs - .float() et .long() remplacent numpy
        image_t = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask_t  = torch.from_numpy(mask).long()

        return {"image": image_t, "label": mask_t}


def build_dataloader(data_path, split, batch_size=2, num_workers=4, img_size=(512, 1024), pin_memory=True, drop_last=None):
    """Construit un DataLoader Cityscapes pour un split donné."""
    train = (split == "train")
    
    if drop_last is None:
        drop_last = train

    transform = CityscapesGenerator(img_size, train=train)
    dataset = CityscapesDataset(data_path, split=split, transform=transform)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        drop_last=drop_last,
    )


def collate_samples(batch):
    """Garde les échantillons séparés : pas d'empilement."""
    return batch


def build_eval_dataloader(
    data_path,
    split,
    img_size,
    original_mask_encoding="trainid",
    limit=None,
    batch_size=1,
    num_workers=0,
):
    """DataLoader d'évaluation : ordre fixe, un échantillon par élément du lot."""
    dataset = CityscapesDataset(
        data_path,
        split=split,
        evaluation=True,
        img_size=img_size,
        original_mask_encoding=original_mask_encoding,
        limit=limit,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_samples,
        pin_memory=False,
        persistent_workers=num_workers > 0,
    )


if __name__ == "__main__":
    for split in ["val"]:
        dl = build_dataloader("samples", split, num_workers=0)
        imgs, masks = next(iter(dl))
        print(f"\n--- {split} ---")
        print(f"images : {imgs.shape} {imgs.dtype} min={imgs.min():.3f} max={imgs.max():.3f}")
        print(f"masks  : {masks.shape} {masks.dtype} unique={torch.unique(masks).tolist()}")