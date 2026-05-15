"""
Compare train vs test data characteristics to find distribution shift.
"""

import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from configs import load_config
from data.dataset import CAMUSDataset, get_patient_split


def compare_train_test(config_path: str = "configs/default.yaml", data_root: str = "./CAMUS_public"):
    config = load_config(config_path)
    dataset_config = config.get("dataset", {})
    
    splits = get_patient_split(
        data_root,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=config.get("experiment", {}).get("seed", 42),
    )
    
    print("="*60)
    print("TRAIN vs TEST DATA COMPARISON")
    print("="*60)
    
    # Load small subset from train
    print("\nLoading train samples...")
    train_dataset = CAMUSDataset(
        root_dir=data_root,
        split="train",
        views=["A2C", "A4C"],
        phases=["ED", "ES"],
        target_structure="LA",
        transform=None,
        image_size=(256, 256),
        patient_ids=splits["train"][:10],  # Just 10 patients
    )
    
    print(f"Train samples: {len(train_dataset)}")
    
    # Collect train statistics
    train_image_means = []
    train_image_stds = []
    train_mask_sums = []
    train_mask_percentages = []
    
    for i in range(min(100, len(train_dataset))):
        sample = train_dataset[i]
        img = sample["image"].numpy()
        mask = sample["mask"].numpy()
        
        train_image_means.append(img.mean())
        train_image_stds.append(img.std())
        train_mask_sums.append(mask.sum())
        train_mask_percentages.append(mask.mean() * 100)
    
    print("\n--- TRAIN SET Statistics ---")
    print(f"Image mean: {np.mean(train_image_means):.4f} ± {np.std(train_image_means):.4f}")
    print(f"Image std: {np.mean(train_image_stds):.4f} ± {np.std(train_image_stds):.4f}")
    print(f"Mask sum (LA pixels): {np.mean(train_mask_sums):.0f} ± {np.std(train_mask_sums):.0f}")
    print(f"Mask percentage: {np.mean(train_mask_percentages):.2f}% ± {np.std(train_mask_percentages):.2f}%")
    
    # Check for empty masks
    empty_train = sum(1 for s in train_mask_sums if s < 100)
    print(f"Nearly empty masks (< 100 pixels): {empty_train}/{len(train_mask_sums)}")
    
    # Load small subset from test
    print("\nLoading test samples...")
    test_dataset = CAMUSDataset(
        root_dir=data_root,
        split="test",
        views=["A2C", "A4C"],
        phases=["ED", "ES"],
        target_structure="LA",
        transform=None,
        image_size=(256, 256),
        patient_ids=splits["test"][:10],
    )
    
    print(f"Test samples: {len(test_dataset)}")
    
    # Collect test statistics
    test_image_means = []
    test_image_stds = []
    test_mask_sums = []
    test_mask_percentages = []
    
    for i in range(min(100, len(test_dataset))):
        sample = test_dataset[i]
        img = sample["image"].numpy()
        mask = sample["mask"].numpy()
        
        test_image_means.append(img.mean())
        test_image_stds.append(img.std())
        test_mask_sums.append(mask.sum())
        test_mask_percentages.append(mask.mean() * 100)
    
    print("\n--- TEST SET Statistics ---")
    print(f"Image mean: {np.mean(test_image_means):.4f} ± {np.std(test_image_means):.4f}")
    print(f"Image std: {np.mean(test_image_stds):.4f} ± {np.std(test_image_stds):.4f}")
    print(f"Mask sum (LA pixels): {np.mean(test_mask_sums):.0f} ± {np.std(test_mask_sums):.0f}")
    print(f"Mask percentage: {np.mean(test_mask_percentages):.2f}% ± {np.std(test_mask_percentages):.2f}%")
    
    # Check for empty masks
    empty_test = sum(1 for s in test_mask_sums if s < 100)
    print(f"Nearly empty masks (< 100 pixels): {empty_test}/{len(test_mask_sums)}")
    
    # Detailed look at masks with very few LA pixels
    print("\n" + "="*60)
    print("Samples with VERY SMALL LA regions (< 500 pixels)")
    print("="*60)
    
    small_la_count = 0
    for i in range(len(test_dataset)):
        sample = test_dataset[i]
        mask = sample["mask"].numpy()
        mask_sum = mask.sum()
        
        if mask_sum < 500:
            small_la_count += 1
            if small_la_count <= 10:
                print(f"  {sample['patient_id']} {sample['view']} {sample['phase']}: {mask_sum:.0f} LA pixels")
    
    print(f"\nTotal samples with < 500 LA pixels: {small_la_count}/{len(test_dataset)}")
    
    # Compare image value ranges
    print("\n" + "="*60)
    print("Image Value Range Check")
    print("="*60)
    
    print("\nTrain image ranges (first 10):")
    for i in range(min(10, len(train_dataset))):
        img = train_dataset[i]["image"].numpy()
        print(f"  Sample {i}: [{img.min():.3f}, {img.max():.3f}]")
    
    print("\nTest image ranges (first 10):")
    for i in range(min(10, len(test_dataset))):
        img = test_dataset[i]["image"].numpy()
        print(f"  Sample {i}: [{img.min():.3f}, {img.max():.3f}]")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-root", default="./CAMUS_public")
    args = parser.parse_args()
    
    compare_train_test(args.config, args.data_root)
