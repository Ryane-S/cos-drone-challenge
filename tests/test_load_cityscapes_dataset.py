import pytest
import torch

from dataset_loaders.load_cityscapes_dataset import CityscapesDataset, CityscapesGenerator


# Tests de chargement du dataset
def test_dataset_length(mock_synthetic_dataset):
    ds = CityscapesDataset(data_path=mock_synthetic_dataset, split="val", transform=None)
    assert len(ds) == 1

def test_dataset_getitem_returns_tuple(mock_synthetic_dataset):
    ds = CityscapesDataset(data_path=mock_synthetic_dataset, split="val", transform=None)
    item = ds[0]
    assert isinstance(item, tuple)
    assert len(item) == 2

# Tests des formats et types
def test_dataset_formats_and_types(mock_synthetic_dataset):
    transform = CityscapesGenerator(output_size=(512, 1024), train=False)
    ds = CityscapesDataset(data_path=mock_synthetic_dataset, split="val", transform=transform)
    
    img, mask = ds[0]

    assert isinstance(img, torch.Tensor)
    assert img.shape == (3, 512, 1024)
    assert img.dtype == torch.float32
    assert img.min() >= 0.0 and img.max() <= 1.0

    assert isinstance(mask, torch.Tensor)
    assert mask.shape == (512, 1024)
    assert mask.dtype == torch.int64

# Test de gestion des erreurs
def test_dataset_missing_folder_error(tmp_path):
    empty_dir = tmp_path / "laser" / "val"
    empty_dir.mkdir(parents=True)
    
    with pytest.raises(FileNotFoundError):
        CityscapesDataset(data_path=tmp_path, split="val", transform=None)