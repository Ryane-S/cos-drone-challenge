import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from preprocessing.synthetic_dataset_generation.generate_cityscapes_synthetic_dataset import (
    seed_for, 
    compute_out_dir,
    is_png_valid,
    is_text_valid,
    is_metadata_valid,
    is_sample_complete,
    process_single_image
)


# Tests de génération des seeds
def test_same_images_generate_same_seeds():
    seed1 = seed_for("test_image_path")
    seed2 = seed_for("test_image_path")
    assert seed1 == seed2

def test_different_images_generate_different_seeds():
    seed1 = seed_for("test_image_path1")
    seed2 = seed_for("test_image_path2")
    assert seed1 != seed2

# Tests de construction du chemin du dossier de sortie
def test_compute_out_dir_with_city_name():
    for split in  ["train", "val", "test"]:
        data_path = Path("data/cityscapes")
        img_path = data_path / "leftImg8bit" / split / "aachen/image.png"
        laser_root = data_path / "laser"
        output_path = compute_out_dir(img_path, data_path, split, laser_root)
        assert str(output_path) == f"data/cityscapes/laser/{split}/aachen/image"

def test_compute_out_dir_without_city_name():
    for split in ["train", "val", "test"]:
        data_path = Path("data/cityscapes")
        img_path = data_path / "leftImg8bit" / split / "frankfurt_000001.png"
        laser_root = data_path / "laser"
        output_path = compute_out_dir(img_path, data_path, split, laser_root)
        assert str(output_path) == f"data/cityscapes/laser/{split}/frankfurt/frankfurt_000001"

# Tests de vérification d'intégrité d'une image PNG
def test_is_true_png_valid(tmp_path):
    dummy_png = tmp_path / "test_image.png"
    img = Image.new("RGB", (100, 100), color="red")
    img.save(dummy_png)
    assert is_png_valid(dummy_png)

def test_is_not_existant_png_valid(tmp_path):
    dummy_png = tmp_path / "test_image.png"
    assert not is_png_valid(dummy_png)

def test_is_empty_png_valid(tmp_path):
    dummy_png = tmp_path / "test_image.png"
    dummy_png.touch()
    assert not is_png_valid(dummy_png)

def test_is_false_png_valid(tmp_path):
    dummy_png = tmp_path / "test_image.png"
    dummy_png.write_text("urban_object")
    assert not is_png_valid(dummy_png)

# Tests de vérification d'intégrité du fichier texte contenant la classe d'une image
def test_is_text_file_valid(tmp_path):
    dummy_txt = tmp_path / "test.txt"
    dummy_txt.write_text("urban_object")
    assert is_text_valid(dummy_txt)

def test_is_non_existant_text_file_valid(tmp_path):
    dummy_txt = tmp_path / "test.txt"
    assert not is_text_valid(dummy_txt)

def test_is_empty_text_file_valid(tmp_path):
    dummy_txt = tmp_path / "test.txt"
    dummy_txt.touch()
    assert not is_text_valid(dummy_txt)

# Tests de vérification d'intégrité du JSON contenant les metadata du laser
def test_is_metadata_valid_perfect(tmp_path):
    file_path = tmp_path / "meta_ok.json"
    file_path.write_text('{"seed": 42, "contour": []}', encoding="utf-8")
    assert is_metadata_valid(file_path)

def test_is_malformed_metadata_valid(tmp_path):
    file_path = tmp_path / "meta_bad.json"
    file_path.write_text('{"seed": 42, "contour": [', encoding="utf-8")
    assert not is_metadata_valid(file_path)

def test_is_missing_key_metadata_valid(tmp_path):
    file_path = tmp_path / "meta_missing.json"
    file_path.write_text('{"seed": 42}', encoding="utf-8")
    assert not is_metadata_valid(file_path)

def test_is_empty_metadata_file_valid(tmp_path):
    file_path = tmp_path / "meta_empty.json"
    file_path.touch()
    assert not is_metadata_valid(file_path)

# Tests de vérification d'intégrité globale
def test_is_sample_complete_valid(sample_dir):
    assert is_sample_complete(sample_dir)

def test_is_sample_complete_missing_file(sample_dir):
    (sample_dir / "laser_mask.png").unlink()
    assert not is_sample_complete(sample_dir)

def test_is_sample_complete_invalid_file(sample_dir):
    (sample_dir / "metadata.json").touch()
    assert is_sample_complete(sample_dir)

def test_is_sample_complete_not_a_directory(tmp_path):
    file_path = tmp_path / "just_a_file.txt"
    file_path.touch()
    assert not is_sample_complete(file_path)

# Test de vérification du script de génération
def test_process_single_image_generation(mock_cityscapes_sample):
    img_path, mask_path, out_dir = mock_cityscapes_sample

    fake_metadata = {
        "seed": 1234,
        "contour": [(29, 25), (29, 26), (30, 25), (30, 26)],
        "params": {},
    }
    fake_result_image = np.zeros((50, 50, 3), dtype=float)

    with patch(
        "preprocessing.synthetic_dataset_generation.generate_cityscapes_synthetic_dataset.generate_synthetic_laser"
    ) as mock_gen:
        # On force la fonction à retourner nos fausses données
        mock_gen.return_value = (fake_result_image, fake_metadata)

        # Lancement de la génération
        process_single_image(img_path, mask_path, out_dir)

    # Vérifier que les 7 fichiers sont créés
    assert (out_dir / "original.png").exists()
    assert (out_dir / "laser.png").exists()
    assert (out_dir / "original_mask.png").exists()
    assert (out_dir / "laser_mask.png").exists()
    assert (out_dir / "laser_mask_alone.png").exists()
    assert (out_dir / "class.txt").exists()
    assert (out_dir / "metadata.json").exists()

    # Vérifier laser_mask_alone.png (0 et 255)
    mask_alone = np.array(Image.open(out_dir / "laser_mask_alone.png"))
    assert np.all(mask_alone[29:31, 25:27] == 255)
    assert mask_alone[0, 0] == 0
    assert np.sum(mask_alone == 255) == 4

    # Vérifier laser_mask.png (Les classes + 19)
    laser_mask = np.array(Image.open(out_dir / "laser_mask.png"))
    assert np.all(laser_mask[29:31, 25:27] == 19)
    assert laser_mask[22, 22] == 13
    assert laser_mask[0, 0] == 0

    # Vérifier original_mask.png
    orig_mask = np.array(Image.open(out_dir / "original_mask.png"))
    assert orig_mask[25, 25] == 13
    assert np.max(orig_mask) == 13

    # Vérifier class.txt
    # Le laser touche la voiture (13 -> 6 vehicle) et la route (0 -> 0 flat)
    classes_txt = (out_dir / "class.txt").read_text()
    assert "6 vehicle" in classes_txt
    assert "0 flat" in classes_txt

    # Vérifier metadata.json
    metadata_json = json.loads((out_dir / "metadata.json").read_text())
    assert metadata_json["seed"] == 1234
    assert len(metadata_json["contour"]) == 4