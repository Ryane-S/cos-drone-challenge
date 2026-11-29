import json

import numpy as np
from PIL import Image
import pytest

from preprocessing.synthetic_dataset_generation.generate_cityscapes_synthetic_dataset import EXPECTED_IMAGES


@pytest.fixture
def sample_dir(tmp_path):
    """Crée un dossier complet avec les 7 fichiers valides."""
    folder = tmp_path / "fake_sample"
    folder.mkdir()

    # 1. Les 5 images PNG
    for img_name in EXPECTED_IMAGES:
        img = Image.new("RGB", (10, 10), color="black")
        img.save(folder / img_name)

    # 2. class.txt
    class_txt = folder / "class.txt"
    class_txt.write_text("0 flat\n6 vehicle\n", encoding="utf-8")

    # 3. metadata.json
    metadata = {"seed": 42, "contour": [[1, 2], [3, 4]], "params": {}}
    meta_json = folder / "metadata.json"
    meta_json.write_text(json.dumps(metadata), encoding="utf-8")

    return folder

@pytest.fixture
def mock_cityscapes_sample(tmp_path):
    """Crée une fausse image de 50x50 et un masque avec de la route (0) et une voiture (13)."""
    img_path = tmp_path / "fake_city_leftImg8bit.png"
    mask_path = tmp_path / "fake_city_gtFine_labelTrainIds.png"
    out_dir = tmp_path / "output" / "fake_city"

    # Image factice noire
    Image.new("RGB", (50, 50), color="black").save(img_path)

    # Masque factice : 0 (route) partout, sauf un carré de 13 (voiture) au centre
    mask_array = np.zeros((50, 50), dtype=np.uint8)
    mask_array[20:30, 20:30] = 13
    Image.fromarray(mask_array).save(mask_path)

    return img_path, mask_path, out_dir

@pytest.fixture
def mock_synthetic_dataset(tmp_path):
    """Crée une arborescence factice avec 1 image pour tester le Dataset."""
    split_dir = tmp_path / "laser" / "val"
    img_dir = split_dir / "frankfurt" / "frankfurt_000001_000019"
    img_dir.mkdir(parents=True)

    # Image 100x200
    img_array = np.zeros((100, 200, 3), dtype=np.uint8)
    img_array[:, :100] = [255, 0, 0]
    img_array[:, 100:] = [0, 0, 255]
    Image.fromarray(img_array).save(img_dir / "laser.png")

    # Masque 100x200
    mask_array = np.zeros((100, 200), dtype=np.uint8)
    mask_array[:, 100:] = 255
    Image.fromarray(mask_array).save(img_dir / "laser_mask.png")

    return tmp_path