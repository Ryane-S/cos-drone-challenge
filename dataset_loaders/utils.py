"""
Fonctions utilitaires pour le dataloader.
"""

import random
import cv2
import numpy as np
from PIL import Image

TRAINID_TO_MERGED = {
    0: 0, 1: 0,                                # flat
    2: 1, 3: 1, 4: 1,                          # construction
    5: 2, 6: 2, 7: 2,                          # urban_object
    8: 3, 9: 3,                                # nature
    10: 4,                                     # sky
    11: 5, 12: 5,                              # human
    13: 6, 14: 6, 15: 6, 16: 6, 17: 6, 18: 6,  # vehicle
    255: 255,                                  # rest
}

CLASS_NAMES = {
    0: "flat",
    1: "construction",
    2: "urban_object",
    3: "nature",
    4: "sky",
    5: "human",
    6: "vehicle",
    255: "rest",
}


def random_rot_flip(image, label):
    """
    Rotation 90°*k + flip aléatoire.
    """
    k = random.randint(0, 3)
    axis = random.randint(0, 1)

    # Rotation 90° * k
    if k == 1:
        image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        label = cv2.rotate(label, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif k == 2:
        image = cv2.rotate(image, cv2.ROTATE_180)
        label = cv2.rotate(label, cv2.ROTATE_180)
    elif k == 3:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        label = cv2.rotate(label, cv2.ROTATE_90_CLOCKWISE)

    # Flip --> 1 = horizontal, 0 = vertical
    if axis == 1:
        image = cv2.flip(image, 1)
        label = cv2.flip(label, 1)
    else:
        image = cv2.flip(image, 0)
        label = cv2.flip(label, 0)

    return image, label


def random_rotate(image, label, max_angle=20):
    """
    Rotation aléatoire ±max_angle.
    """
    h, w = image.shape[:2]
    angle = random.uniform(-max_angle, max_angle)

    # Matrice de rotation autour du centre
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale=1.0)

    # Image : interpolation bicubique, bords reflétés
    image = cv2.warpAffine(
        image, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    # Masque : interpolation nearest, bords dupliqués
    label = cv2.warpAffine(
        label, M, (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_REPLICATE,
    )

    return image, label


def read_mask(path, binary=False):
    """Lit un masque indexé 2D ou un masque binaire 0/1 ou 0/255.

    Un binaire RGB est accepté si ses trois canaux sont identiques.
    Les visualisations RGB des classes Cityscapes sont refusées.
    """
    with Image.open(path) as image:
        mask = np.asarray(image).copy()

    if mask.ndim == 3 and binary and mask.shape[-1] in (3, 4):
        if not np.all(mask[..., :3] == mask[..., :1]):
            raise ValueError(f"{path} : le masque binaire RGB doit être gris.")
        mask = mask[..., 0]

    if mask.ndim != 2:
        raise ValueError(f"{path} : un masque indexé 2D est requis.")

    if binary:
        if not set(np.unique(mask)).issubset({0, 1, 255}):
            raise ValueError(f"{path} : valeurs binaires 0/1 ou 0/255 requises.")
        return mask > 0

    return mask


def support_classes(original, target, encoding):
    """Classes fusionnées recouvertes par le laser, à la résolution native.

    encoding vaut 'trainid' (19 classes initiales) ou 'merged'
    (original_mask.png contient déjà les sept classes regroupées).
    """
    if original.shape != target.shape:
        raise ValueError("Le masque original et le masque laser sont désalignés.")

    ids = np.unique(original[target]).tolist()

    if encoding == "trainid":
        if not set(ids).issubset(TRAINID_TO_MERGED):
            raise ValueError(f"trainIds non reconnus : {ids}")
        ids = sorted({TRAINID_TO_MERGED[value] for value in ids})
    elif encoding != "merged":
        raise ValueError("original_mask_encoding doit valoir 'trainid' ou 'merged'.")

    if not set(ids).issubset(CLASS_NAMES):
        raise ValueError(f"Classes fusionnées non reconnues : {ids}")

    return [CLASS_NAMES[value] for value in ids]
