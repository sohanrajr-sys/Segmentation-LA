"""
Analyze test results to understand the Dice score distribution.
"""

import json
import numpy as np
from collections import defaultdict

def analyze_results(results_path: str = "test_results/test_results_full.json"):
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    raw_metrics = results["raw_metrics"]
    
    print("="*60)
    print("TEST RESULTS ANALYSIS")
    print("="*60)
    
    # Overall distribution
    dice_scores = [m["dice"] for m in raw_metrics]
    
    print(f"\nDice Score Distribution:")
    print(f"  Total samples: {len(dice_scores)}")
    print(f"  Mean: {np.mean(dice_scores):.4f}")
    print(f"  Std: {np.std(dice_scores):.4f}")
    print(f"  Min: {np.min(dice_scores):.4f}")
    print(f"  Max: {np.max(dice_scores):.4f}")
    
    # Histogram
    bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    hist, _ = np.histogram(dice_scores, bins=bins)
    
    print(f"\nDice Score Histogram:")
    for i in range(len(bins)-1):
        bar = "█" * (hist[i] // 10)
        print(f"  {bins[i]:.1f}-{bins[i+1]:.1f}: {hist[i]:4d} {bar}")
    
    # Good vs Bad samples
    good_samples = [m for m in raw_metrics if m["dice"] >= 0.8]
    bad_samples = [m for m in raw_metrics if m["dice"] < 0.3]
    
    print(f"\n✓ Good samples (Dice >= 0.8): {len(good_samples)} ({100*len(good_samples)/len(raw_metrics):.1f}%)")
    print(f"✗ Bad samples (Dice < 0.3): {len(bad_samples)} ({100*len(bad_samples)/len(raw_metrics):.1f}%)")
    
    # Analyze by phase (frame index)
    print(f"\n" + "="*60)
    print("Analysis by Frame Index (phase)")
    print("="*60)
    
    phase_dice = defaultdict(list)
    for m in raw_metrics:
        phase = m["phase"]
        phase_dice[phase].append(m["dice"])
    
    # Sort by frame number
    phases = sorted(phase_dice.keys(), key=lambda x: int(x.split("_")[1]) if x.startswith("frame_") else 0)
    
    print(f"\n{'Phase':<15} {'Count':<8} {'Mean Dice':<12} {'Std':<10}")
    print("-"*50)
    
    for phase in phases[:20]:  # First 20 frames
        scores = phase_dice[phase]
        print(f"{phase:<15} {len(scores):<8} {np.mean(scores):.4f}       {np.std(scores):.4f}")
    
    # Analyze by patient
    print(f"\n" + "="*60)
    print("Analysis by Patient (worst 10)")
    print("="*60)
    
    patient_dice = defaultdict(list)
    for m in raw_metrics:
        patient_dice[m["patient_id"]].append(m["dice"])
    
    patient_means = [(pid, np.mean(scores)) for pid, scores in patient_dice.items()]
    patient_means.sort(key=lambda x: x[1])
    
    print(f"\n{'Patient':<15} {'Mean Dice':<12} {'Samples'}")
    print("-"*40)
    for pid, mean_dice in patient_means[:10]:
        count = len(patient_dice[pid])
        print(f"{pid:<15} {mean_dice:.4f}       {count}")
    
    # Best patients
    print(f"\n" + "="*60)
    print("Best 10 Patients")
    print("="*60)
    print(f"\n{'Patient':<15} {'Mean Dice':<12} {'Samples'}")
    print("-"*40)
    for pid, mean_dice in patient_means[-10:]:
        count = len(patient_dice[pid])
        print(f"{pid:<15} {mean_dice:.4f}       {count}")
    
    # Check if bad samples correlate with specific frames
    print(f"\n" + "="*60)
    print("Bad Samples Analysis (Dice < 0.3)")
    print("="*60)
    
    bad_phases = defaultdict(int)
    for m in bad_samples:
        bad_phases[m["phase"]] += 1
    
    print(f"\nBad samples by frame:")
    bad_phases_sorted = sorted(bad_phases.items(), key=lambda x: -x[1])
    for phase, count in bad_phases_sorted[:10]:
        print(f"  {phase}: {count} bad samples")


if __name__ == "__main__":
    analyze_results()
