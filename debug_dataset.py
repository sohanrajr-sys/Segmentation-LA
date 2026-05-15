"""
Debug script to check dataset loading and mask extraction.
Run this to diagnose low Dice score issues.
"""

import numpy as np
from pathlib import Path
import nibabel as nib
import matplotlib.pyplot as plt

def check_dataset(root_dir: str = "./CAMUS_public"):
    """Check the dataset structure and label values."""
    
    root = Path(root_dir)
    
    # Find data directory
    if (root / "database_nifti").exists():
        data_dir = root / "database_nifti"
    else:
        data_dir = root
    
    print(f"Data directory: {data_dir}")
    
    # Get first patient
    patient_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir() and d.name.startswith("patient")])
    
    if not patient_dirs:
        print("ERROR: No patient directories found!")
        return
    
    print(f"Found {len(patient_dirs)} patients")
    print(f"First patient: {patient_dirs[0].name}")
    
    # Load a sample mask
    patient_dir = patient_dirs[0]
    mask_files = list(patient_dir.glob("*_gt.nii.gz"))
    
    if not mask_files:
        print("ERROR: No mask files found!")
        return
    
    print(f"\nSample mask file: {mask_files[0].name}")
    
    # Load and analyze mask
    mask_nii = nib.load(str(mask_files[0]))
    mask_data = mask_nii.get_fdata()
    
    print(f"\nMask shape: {mask_data.shape}")
    print(f"Mask dtype: {mask_data.dtype}")
    print(f"Unique values in mask: {np.unique(mask_data)}")
    
    # Count pixels per label
    unique, counts = np.unique(mask_data, return_counts=True)
    total_pixels = mask_data.size
    
    print(f"\nLabel distribution:")
    label_names = {0: "Background", 1: "LV cavity", 2: "Myocardium", 3: "LA cavity"}
    for val, count in zip(unique, counts):
        pct = count / total_pixels * 100
        name = label_names.get(int(val), f"Unknown ({val})")
        print(f"  Label {int(val)} ({name}): {count} pixels ({pct:.2f}%)")
    
    # Check if LA (label 3) exists
    la_mask = (mask_data == 3).astype(np.float32)
    la_pixels = np.sum(la_mask)
    
    print(f"\nLA (Left Atrium) analysis:")
    print(f"  LA pixels: {int(la_pixels)}")
    print(f"  LA percentage: {la_pixels / total_pixels * 100:.2f}%")
    
    if la_pixels == 0:
        print("\n⚠️  WARNING: No LA pixels found with label 3!")
        print("   Checking if LA might be under a different label...")
        
        # Check for any non-zero labels
        for val in unique:
            if val != 0:
                print(f"   Label {int(val)} has {np.sum(mask_data == val)} pixels")
    
    # Load corresponding image
    image_name = mask_files[0].name.replace("_gt", "")
    image_path = patient_dir / image_name
    
    if image_path.exists():
        image_nii = nib.load(str(image_path))
        image_data = image_nii.get_fdata()
        print(f"\nImage shape: {image_data.shape}")
        print(f"Image dtype: {image_data.dtype}")
        print(f"Image range: [{image_data.min():.2f}, {image_data.max():.2f}]")
    
    # Check multiple patients
    print("\n" + "="*60)
    print("Checking LA presence across first 10 patients...")
    print("="*60)
    
    la_found = 0
    la_missing = 0
    
    for patient_dir in patient_dirs[:10]:
        mask_files = list(patient_dir.glob("*_gt.nii.gz"))
        for mask_file in mask_files:
            mask_nii = nib.load(str(mask_file))
            mask_data = mask_nii.get_fdata()
            
            if 3 in np.unique(mask_data):
                la_found += 1
            else:
                la_missing += 1
                print(f"  Missing LA in: {mask_file.name}")
                print(f"    Labels present: {np.unique(mask_data)}")
    
    print(f"\nSummary: LA found in {la_found}/{la_found + la_missing} masks")
    
    # Check if it's a 4CH only issue (LA not visible in 2CH)
    print("\n" + "="*60)
    print("Checking LA by view type...")
    print("="*60)
    
    for view in ["2CH", "4CH"]:
        view_masks = list(data_dir.glob(f"patient*/*_{view}_*_gt.nii.gz"))[:20]
        la_count = 0
        for mask_file in view_masks:
            mask_nii = nib.load(str(mask_file))
            mask_data = mask_nii.get_fdata()
            if 3 in np.unique(mask_data):
                la_count += 1
        print(f"  {view}: LA present in {la_count}/{len(view_masks)} masks")


if __name__ == "__main__":
    import sys
    root_dir = sys.argv[1] if len(sys.argv) > 1 else "./CAMUS_public"
    check_dataset(root_dir)
