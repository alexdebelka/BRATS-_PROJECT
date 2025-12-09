#!/usr/bin/env python3


"""
Comprehensive Visualization Suite for BRATS 3D Tumor Segmentation Results
Generates publication-ready visualizations including:
- Performance metrics (Dice scores, volumes)
- Statistical analysis (scatter plots, Bland-Altman, distributions)
- 3D anatomical views
- Comparison grids (best/median/worst cases)
- Slice-based visualizations

Author: Generated for BRATS Project
Date: 2025-12-09
"""

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage import morphology, measure
from skimage.measure import label
import glob
import os
from pathlib import Path
from scipy import stats

# Set publication-quality style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'sans-serif'

# Configuration
BASE_PATH = Path("/Users/alexdebelka/Downloads/BRATS _PROJECT/training_data_additional")
OUTPUT_BASE = Path("/Users/alexdebelka/Downloads/BRATS _PROJECT/visualizations")
NUM_PATIENTS = 10

# Create output directories
DIRS = {
    'performance': OUTPUT_BASE / 'performance',
    'statistical': OUTPUT_BASE / 'statistical',
    '3d_views': OUTPUT_BASE / '3d_views',
    'comparison': OUTPUT_BASE / 'comparison',
    'slices': OUTPUT_BASE / 'slices'
}

for dir_path in DIRS.values():
    dir_path.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("COMPREHENSIVE VISUALIZATION SUITE")
print("=" * 70)


def segment_patient(patient_dir):
    """Segment a single patient using the standard pipeline."""
    patient_id = os.path.basename(patient_dir)
    
    # Load files
    flair_path = os.path.join(patient_dir, f"{patient_id}-t2f.nii.gz")
    t1ce_path = os.path.join(patient_dir, f"{patient_id}-t1c.nii.gz")
    seg_path = os.path.join(patient_dir, f"{patient_id}-seg.nii.gz")
    
    flair_data = nib.load(flair_path).get_fdata()
    t1ce_data = nib.load(t1ce_path).get_fdata()
    seg_data = nib.load(seg_path).get_fdata()
    
    # Normalize
    mask_f = flair_data > 0
    flair_norm = np.zeros_like(flair_data, dtype=np.float32)
    flair_norm[mask_f] = (flair_data[mask_f] - flair_data[mask_f].mean()) / flair_data[mask_f].std()
    
    mask_t = t1ce_data > 0
    t1ce_norm = np.zeros_like(t1ce_data, dtype=np.float32)
    t1ce_norm[mask_t] = (t1ce_data[mask_t] - t1ce_data[mask_t].mean()) / t1ce_data[mask_t].std()
    
    # Combine and segment
    combined = np.maximum(flair_norm, t1ce_norm)
    thresh = np.percentile(combined[combined > 0], 72)
    prediction = (combined > thresh)
    
    # Morphology
    ball = morphology.ball(2)
    prediction = morphology.opening(prediction, ball)
    prediction = morphology.closing(prediction, ball)
    
    # Keep largest component
    labeled = label(prediction)
    if labeled.max() > 0:
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        largest_label = sizes.argmax()
        prediction = (labeled == largest_label)
    
    # Calculate metrics
    ground_truth = (seg_data > 0)
    overlap = prediction & ground_truth
    dice = (2 * overlap.sum()) / (prediction.sum() + ground_truth.sum()) if (prediction.sum() + ground_truth.sum()) > 0 else 0
    
    # Calculate volumes
    nii_obj = nib.load(seg_path)
    voxel_vol = np.prod(nii_obj.header.get_zooms())
    pred_volume = prediction.sum() * voxel_vol / 1000  # cm³
    gt_volume = ground_truth.sum() * voxel_vol / 1000  # cm³
    
    return {
        'patient_id': patient_id,
        'dice': dice,
        'pred_volume': pred_volume,
        'gt_volume': gt_volume,
        'prediction': prediction,
        'ground_truth': ground_truth,
        'flair': flair_data,
        't1ce': t1ce_data
    }


print("\n[1/7] Loading and segmenting patients...")
patient_dirs = sorted(glob.glob(os.path.join(BASE_PATH, '*-100')))[:NUM_PATIENTS]
results = []

for i, patient_dir in enumerate(patient_dirs, 1):
    patient_id = os.path.basename(patient_dir)
    print(f"  Processing {i}/{NUM_PATIENTS}: {patient_id}...", end='\r')
    try:
        result = segment_patient(patient_dir)
        results.append(result)
    except Exception as e:
        print(f"\n  Error processing {patient_id}: {e}")

print(f"\n  ✓ Successfully processed {len(results)} patients")

# Extract metrics
patient_ids = [r['patient_id'] for r in results]
dice_scores = np.array([r['dice'] for r in results])
pred_volumes = np.array([r['pred_volume'] for r in results])
gt_volumes = np.array([r['gt_volume'] for r in results])
volume_errors = pred_volumes - gt_volumes
volume_errors_pct = (volume_errors / gt_volumes) * 100


# ============================================================
# SECTION 1: PERFORMANCE VISUALIZATIONS
# ============================================================
print("\n[2/7] Creating performance visualizations...")

# 1.1 Dice Score Bar Chart
fig, ax = plt.subplots(figsize=(12, 6))
colors = ['red' if d < 0.6 else 'orange' if d < 0.8 else 'green' for d in dice_scores]
bars = ax.bar(range(len(dice_scores)), dice_scores, color=colors, alpha=0.7, edgecolor='black')
ax.axhline(y=np.mean(dice_scores), color='blue', linestyle='--', linewidth=2, label=f'Mean: {np.mean(dice_scores):.3f}')
ax.axhline(y=np.median(dice_scores), color='purple', linestyle=':', linewidth=2, label=f'Median: {np.median(dice_scores):.3f}')
ax.set_xlabel('Patient', fontweight='bold', fontsize=12)
ax.set_ylabel('Dice Score', fontweight='bold', fontsize=12)
ax.set_title('Dice Scores Across Patients\n(Green: Good ≥0.8 | Orange: Medium 0.6-0.8 | Red: Poor <0.6)', 
             fontweight='bold', fontsize=14)
ax.set_xticks(range(len(patient_ids)))
ax.set_xticklabels([p.split('-')[-1] for p in patient_ids], rotation=45, ha='right')
ax.set_ylim(0, 1.0)
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(DIRS['performance'] / 'dice_scores_bar.png', bbox_inches='tight')
plt.close()
print("  ✓ Dice bar chart saved")

# 1.2 Dice Score Box Plot
fig, ax = plt.subplots(figsize=(8, 6))
bp = ax.boxplot([dice_scores], widths=0.6, patch_artist=True,
                 boxprops=dict(facecolor='lightblue', alpha=0.7),
                 medianprops=dict(color='red', linewidth=2),
                 whiskerprops=dict(linewidth=1.5),
                 capprops=dict(linewidth=1.5))
ax.scatter([1]*len(dice_scores), dice_scores, alpha=0.5, s=100, c='darkblue', zorder=3)
ax.set_ylabel('Dice Score', fontweight='bold', fontsize=12)
ax.set_title('Dice Score Distribution', fontweight='bold', fontsize=14)
ax.set_xticklabels(['All Patients'])
stats_text = f"Mean: {np.mean(dice_scores):.3f}\nMedian: {np.median(dice_scores):.3f}\nStd: {np.std(dice_scores):.3f}\nMin: {np.min(dice_scores):.3f}\nMax: {np.max(dice_scores):.3f}"
ax.text(1.3, 0.5, stats_text, fontsize=10, verticalalignment='center',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(DIRS['performance'] / 'dice_boxplot.png', bbox_inches='tight')
plt.close()
print("  ✓ Dice boxplot saved")

# 1.3 Volume Scatter Plot
fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(gt_volumes, pred_volumes, s=150, alpha=0.6, c=dice_scores, cmap='RdYlGn', edgecolors='black', linewidth=1.5)
cbar = plt.colorbar(ax.collections[0], ax=ax)
cbar.set_label('Dice Score', fontweight='bold')

# Identity line
max_vol = max(gt_volumes.max(), pred_volumes.max())
ax.plot([0, max_vol], [0, max_vol], 'k--', linewidth=2, label='Perfect Agreement', alpha=0.5)

# Regression line
slope, intercept, r_value, p_value, std_err = stats.linregress(gt_volumes, pred_volumes)
line_x = np.array([gt_volumes.min(), gt_volumes.max()])
line_y = slope * line_x + intercept
ax.plot(line_x, line_y, 'r-', linewidth=2, label=f'Regression (R²={r_value**2:.3f})')

ax.set_xlabel('Ground Truth Volume (cm³)', fontweight='bold', fontsize=12)
ax.set_ylabel('Predicted Volume (cm³)', fontweight='bold', fontsize=12)
ax.set_title('Predicted vs Ground Truth Tumor Volumes', fontweight='bold', fontsize=14)
ax.legend()
ax.grid(alpha=0.3)
ax.set_aspect('equal', adjustable='box')
plt.tight_layout()
plt.savefig(DIRS['performance'] / 'volume_scatter.png', bbox_inches='tight')
plt.close()
print("  ✓ Volume scatter plot saved")

# 1.4 Bland-Altman Plot
fig, ax = plt.subplots(figsize=(10, 6))
mean_volumes = (pred_volumes + gt_volumes) / 2
diff_volumes = pred_volumes - gt_volumes
mean_diff = np.mean(diff_volumes)
std_diff = np.std(diff_volumes)

ax.scatter(mean_volumes, diff_volumes, s=150, alpha=0.6, c=dice_scores, cmap='RdYlGn', edgecolors='black', linewidth=1.5)
ax.axhline(mean_diff, color='blue', linestyle='-', linewidth=2, label=f'Mean Diff: {mean_diff:.2f} cm³')
ax.axhline(mean_diff + 1.96*std_diff, color='red', linestyle='--', linewidth=2, label=f'+1.96 SD: {mean_diff + 1.96*std_diff:.2f}')
ax.axhline(mean_diff - 1.96*std_diff, color='red', linestyle='--', linewidth=2, label=f'-1.96 SD: {mean_diff - 1.96*std_diff:.2f}')
ax.axhline(0, color='gray', linestyle=':', linewidth=1, alpha=0.5)

ax.set_xlabel('Mean Volume [(Pred + GT) / 2] (cm³)', fontweight='bold', fontsize=12)
ax.set_ylabel('Difference (Pred - GT) (cm³)', fontweight='bold', fontsize=12)
ax.set_title('Bland-Altman Plot: Agreement Between Methods', fontweight='bold', fontsize=14)
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(DIRS['performance'] / 'bland_altman.png', bbox_inches='tight')
plt.close()
print("  ✓ Bland-Altman plot saved")


# ============================================================
# SECTION 2: STATISTICAL ANALYSIS
# ============================================================
print("\n[3/7] Creating statistical visualizations...")

# 2.1 Volume Error Distribution
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Absolute error
ax1.hist(np.abs(volume_errors), bins=10, color='skyblue', alpha=0.7, edgecolor='black')
ax1.axvline(np.mean(np.abs(volume_errors)), color='red', linestyle='--', linewidth=2, 
            label=f'Mean: {np.mean(np.abs(volume_errors)):.2f} cm³')
ax1.set_xlabel('Absolute Volume Error (cm³)', fontweight='bold', fontsize=12)
ax1.set_ylabel('Frequency', fontweight='bold', fontsize=12)
ax1.set_title('Absolute Volume Error Distribution', fontweight='bold', fontsize=13)
ax1.legend()
ax1.grid(alpha=0.3)

# Relative error
ax2.hist(volume_errors_pct, bins=10, color='lightcoral', alpha=0.7, edgecolor='black')
ax2.axvline(np.mean(volume_errors_pct), color='red', linestyle='--', linewidth=2,
            label=f'Mean: {np.mean(volume_errors_pct):.1f}%')
ax2.axvline(0, color='green', linestyle='-', linewidth=1, alpha=0.5)
ax2.set_xlabel('Relative Volume Error (%)', fontweight='bold', fontsize=12)
ax2.set_ylabel('Frequency', fontweight='bold', fontsize=12)
ax2.set_title('Relative Volume Error Distribution', fontweight='bold', fontsize=13)
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(DIRS['statistical'] / 'volume_error_dist.png', bbox_inches='tight')
plt.close()
print("  ✓ Volume error distribution saved")

# 2.2 Patient-wise Performance Heatmap
metrics_matrix = np.array([
    dice_scores,
    volume_errors_pct,
    np.abs(volume_errors)
]).T

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(metrics_matrix, cmap='RdYlGn', aspect='auto')
ax.set_xticks(np.arange(3))
ax.set_yticks(np.arange(len(patient_ids)))
ax.set_xticklabels(['Dice Score', 'Vol Error (%)', 'Abs Error (cm³)'], fontweight='bold')
ax.set_yticklabels([p.split('-')[-1] for p in patient_ids])
ax.set_ylabel('Patient ID', fontweight='bold', fontsize=12)
ax.set_title('Patient-wise Performance Heatmap', fontweight='bold', fontsize=14)

# Add text annotations
for i in range(len(patient_ids)):
    for j in range(3):
        text = ax.text(j, i, f'{metrics_matrix[i, j]:.2f}',
                      ha="center", va="center", color="black", fontsize=9, fontweight='bold')

plt.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig(DIRS['statistical'] / 'patient_heatmap.png', bbox_inches='tight')
plt.close()
print("  ✓ Patient heatmap saved")

# 2.3 Correlation Matrix
correlation_data = {
    'Dice': dice_scores,
    'Pred Vol': pred_volumes,
    'GT Vol': gt_volumes,
    'Vol Error': volume_errors
}
import pandas as pd
df = pd.DataFrame(correlation_data)
corr_matrix = df.corr()

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title('Correlation Matrix of Metrics', fontweight='bold', fontsize=14)
plt.tight_layout()
plt.savefig(DIRS['statistical'] / 'correlation_heatmap.png', bbox_inches='tight')
plt.close()
print("  ✓ Correlation heatmap saved")


# ============================================================
# SECTION 3: 3D VISUALIZATIONS
# ============================================================
print("\n[4/7] Creating 3D visualizations...")

# Find best patient
best_idx = np.argmax(dice_scores)
best_result = results[best_idx]

# 3.1 Multi-angle 3D View
print("  Generating 3D meshes...")
verts_pred, faces_pred, _, _ = measure.marching_cubes(best_result['prediction'], level=0.5)
verts_gt, faces_gt, _, _ = measure.marching_cubes(best_result['ground_truth'], level=0.5)

fig = plt.figure(figsize=(16, 12))
angles = [(20, 45), (20, 135), (20, 225), (20, 315)]
titles = ['Front View', 'Right Side', 'Back View', 'Left Side']

for idx, (elev, azim) in enumerate(angles, 1):
    ax = fig.add_subplot(2, 2, idx, projection='3d')
    
    # Add meshes
    pred_mesh = Poly3DCollection(verts_pred[faces_pred], alpha=0.6, facecolor='red', edgecolor='darkred', linewidth=0.1)
    gt_mesh = Poly3DCollection(verts_gt[faces_gt], alpha=0.4, facecolor='blue', edgecolor='darkblue', linewidth=0.1)
    ax.add_collection3d(pred_mesh)
    ax.add_collection3d(gt_mesh)
    
    # Set limits
    all_verts = np.vstack([verts_pred, verts_gt])
    ax.set_xlim(all_verts[:, 0].min(), all_verts[:, 0].max())
    ax.set_ylim(all_verts[:, 1].min(), all_verts[:, 1].max())
    ax.set_zlim(all_verts[:, 2].min(), all_verts[:, 2].max())
    
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(titles[idx-1], fontweight='bold', fontsize=12)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

fig.suptitle(f'{best_result["patient_id"]} - Multi-Angle 3D Views\nDice: {best_result["dice"]:.3f} | Red=Prediction, Blue=Ground Truth',
             fontweight='bold', fontsize=16)
plt.tight_layout()
plt.savefig(DIRS['3d_views'] / 'multi_angle_view.png', bbox_inches='tight')
plt.close()
print("  ✓ Multi-angle 3D view saved")

# 3.2 Semi-transparent overlay (single angle, better visibility)
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

pred_mesh = Poly3DCollection(verts_pred[faces_pred], alpha=0.5, facecolor='red', edgecolor='none')
gt_mesh = Poly3DCollection(verts_gt[faces_gt], alpha=0.3, facecolor='blue', edgecolor='none')
ax.add_collection3d(pred_mesh)
ax.add_collection3d(gt_mesh)

all_verts = np.vstack([verts_pred, verts_gt])
ax.set_xlim(all_verts[:, 0].min(), all_verts[:, 0].max())
ax.set_ylim(all_verts[:, 1].min(), all_verts[:, 1].max())
ax.set_zlim(all_verts[:, 2].min(), all_verts[:, 2].max())
ax.view_init(elev=20, azim=45)
ax.set_xlabel('X', fontweight='bold')
ax.set_ylabel('Y', fontweight='bold')
ax.set_zlabel('Z', fontweight='bold')
ax.set_title(f'{best_result["patient_id"]} - Overlay Comparison\nDice: {best_result["dice"]:.3f}',
             fontweight='bold', fontsize=14)

plt.tight_layout()
plt.savefig(DIRS['3d_views'] / 'overlay_comparison.png', bbox_inches='tight')
plt.close()
print("  ✓ 3D overlay saved")


# ============================================================
# SECTION 4: COMPARISON GRIDS
# ============================================================
print("\n[5/7] Creating comparison grids...")

# 4.1 Best/Median/Worst Grid
best_idx = np.argmax(dice_scores)
median_idx = np.argsort(dice_scores)[len(dice_scores)//2]
worst_idx = np.argmin(dice_scores)

showcase_indices = [best_idx, median_idx, worst_idx]
showcase_labels = ['Best', 'Median', 'Worst']

fig = plt.figure(figsize=(15, 12))
gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.2)

for row, (idx, label) in enumerate(zip(showcase_indices, showcase_labels)):
    result = results[idx]
    
    # Find a good slice (middle of tumor)
    tumor_slices = np.where(result['ground_truth'].sum(axis=(0, 1)) > 0)[0]
    if len(tumor_slices) > 0:
        slice_idx = tumor_slices[len(tumor_slices)//2]
    else:
        slice_idx = result['ground_truth'].shape[2] // 2
    
    # Prediction
    ax1 = fig.add_subplot(gs[row, 0])
    ax1.imshow(result['prediction'][:, :, slice_idx].T, cmap='Reds', origin='lower')
    ax1.set_title(f'{label} - Prediction', fontweight='bold')
    ax1.axis('off')
    
    # Ground Truth
    ax2 = fig.add_subplot(gs[row, 1])
    ax2.imshow(result['ground_truth'][:, :, slice_idx].T, cmap='Blues', origin='lower')
    ax2.set_title(f'{label} - Ground Truth', fontweight='bold')
    ax2.axis('off')
    
    # Overlay
    ax3 = fig.add_subplot(gs[row, 2])
    combined = result['prediction'][:, :, slice_idx]*2 + result['ground_truth'][:, :, slice_idx]*1
    ax3.imshow(combined.T, cmap='viridis', origin='lower')
    ax3.set_title(f'{label} - Overlay\nDice: {result["dice"]:.3f}', fontweight='bold')
    ax3.axis('off')

fig.suptitle('Best, Median, and Worst Cases Comparison', fontweight='bold', fontsize=16)
plt.savefig(DIRS['comparison'] / 'best_median_worst_grid.png', bbox_inches='tight')
plt.close()
print("  ✓ Best/median/worst grid saved")

# 4.2 Top 6 Patients Montage
top_indices = np.argsort(dice_scores)[-6:][::-1]

fig = plt.figure(figsize=(18, 12))
gs = GridSpec(3, 6, figure=fig, hspace=0.25, wspace=0.15)

for i, idx in enumerate(top_indices):
    result = results[idx]
    
    # Find tumor slice
    tumor_slices = np.where(result['ground_truth'].sum(axis=(0, 1)) > 0)[0]
    if len(tumor_slices) > 0:
        slice_idx = tumor_slices[len(tumor_slices)//2]
    else:
        slice_idx = result['ground_truth'].shape[2] // 2
    
    # FLAIR
    ax1 = fig.add_subplot(gs[0, i])
    ax1.imshow(result['flair'][:, :, slice_idx].T, cmap='gray', origin='lower')
    if i == 0:
        ax1.set_ylabel('FLAIR', fontweight='bold', fontsize=12)
    ax1.set_title(f'{result["patient_id"].split("-")[-2]}', fontweight='bold', fontsize=10)  # Use patient number
    ax1.axis('off')
    
    # Prediction
    ax2 = fig.add_subplot(gs[1, i])
    ax2.imshow(result['prediction'][:, :, slice_idx].T, cmap='Reds', origin='lower')
    if i == 0:
        ax2.set_ylabel('Prediction', fontweight='bold', fontsize=12)
    ax2.axis('off')
    
    # Ground Truth
    ax3 = fig.add_subplot(gs[2, i])
    ax3.imshow(result['ground_truth'][:, :, slice_idx].T, cmap='Blues', origin='lower')
    if i == 0:
        ax3.set_ylabel('Ground Truth', fontweight='bold', fontsize=12)
    ax3.set_xlabel(f'Dice: {result["dice"]:.3f}', fontweight='bold', fontsize=10)
    ax3.axis('off')

fig.suptitle('Top 6 Patients by Dice Score', fontweight='bold', fontsize=16)
plt.savefig(DIRS['comparison'] / 'top_patients_montage.png', bbox_inches='tight')
plt.close()
print("  ✓ Top patients montage saved")


# ============================================================
# SECTION 5: SLICE-BASED VISUALIZATIONS
# ============================================================
print("\n[6/7] Creating slice-based visualizations...")

# Use best patient for detailed views
best_result = results[best_idx]

# 5.1 Slice Montage (progression through brain)
tumor_slices = np.where(best_result['ground_truth'].sum(axis=(0, 1)) > 0)[0]
selected_slices = np.linspace(tumor_slices[0], tumor_slices[-1], 9, dtype=int)

fig, axes = plt.subplots(3, 3, figsize=(15, 15))
axes = axes.flatten()

for i, slice_idx in enumerate(selected_slices):
    combined = best_result['prediction'][:, :, slice_idx]*2 + best_result['ground_truth'][:, :, slice_idx]*1
    axes[i].imshow(best_result['flair'][:, :, slice_idx].T, cmap='gray', origin='lower', alpha=0.7)
    axes[i].imshow(combined.T, cmap='viridis', origin='lower', alpha=0.6)
    axes[i].set_title(f'Slice {slice_idx}', fontweight='bold')
    axes[i].axis('off')

fig.suptitle(f'{best_result["patient_id"]} - Tumor Progression Through Slices', fontweight='bold', fontsize=16)
plt.tight_layout()
plt.savefig(DIRS['slices'] / 'slice_montage.png', bbox_inches='tight')
plt.close()
print("  ✓ Slice montage saved")

# 5.2 Edge Overlay
from scipy import ndimage

middle_slice = tumor_slices[len(tumor_slices)//2]

# Get edges
pred_edges = ndimage.sobel(best_result['prediction'][:, :, middle_slice].astype(float))
gt_edges = ndimage.sobel(best_result['ground_truth'][:, :, middle_slice].astype(float))

fig, ax = plt.subplots(figsize=(10, 10))
ax.imshow(best_result['flair'][:, :, middle_slice].T, cmap='gray', origin='lower')
ax.contour(pred_edges.T, colors='red', linewidths=2, levels=[0.5], label='Prediction')
ax.contour(gt_edges.T, colors='blue', linewidths=2, levels=[0.5], label='Ground Truth')
ax.set_title(f'{best_result["patient_id"]} - Edge Overlay (Contours Only)\nSlice {middle_slice}',
             fontweight='bold', fontsize=14)
ax.axis('off')
ax.legend(loc='upper right', fontsize=12)
plt.tight_layout()
plt.savefig(DIRS['slices'] / 'edge_overlay.png', bbox_inches='tight')
plt.close()
print("  ✓ Edge overlay saved")

# 5.3 Color-coded Error Map
tp = best_result['prediction'][:, :, middle_slice] & best_result['ground_truth'][:, :, middle_slice]  # True Positive
fp = best_result['prediction'][:, :, middle_slice] & ~best_result['ground_truth'][:, :, middle_slice]  # False Positive
fn = ~best_result['prediction'][:, :, middle_slice] & best_result['ground_truth'][:, :, middle_slice]  # False Negative

error_map = np.zeros((*tp.shape, 3))
error_map[tp, 1] = 1  # Green for correct
error_map[fp, 0] = 1  # Red for false positive
error_map[fn, 2] = 1  # Blue for false negative

fig, ax = plt.subplots(figsize=(10, 10))
ax.imshow(best_result['flair'][:, :, middle_slice].T, cmap='gray', origin='lower', alpha=0.7)
ax.imshow(np.transpose(error_map, (1, 0, 2)), origin='lower', alpha=0.6)  # Transpose XY, keep color channel
ax.set_title(f'{best_result["patient_id"]} - Error Map\nGreen=Correct | Red=False Positive | Blue=False Negative',
             fontweight='bold', fontsize=14)
ax.axis('off')

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='green', label='True Positive'),
    Patch(facecolor='red', label='False Positive'),
    Patch(facecolor='blue', label='False Negative')
]
ax.legend(handles=legend_elements, loc='upper right', fontsize=12, 
          facecolor='white', edgecolor='black', framealpha=0.9)

plt.tight_layout()
plt.savefig(DIRS['slices'] / 'error_map.png', bbox_inches='tight')
plt.close()
print("  ✓ Error map saved")


# ============================================================
# SECTION 6: SUMMARY DASHBOARD
# ============================================================
print("\n[7/7] Creating summary dashboard...")

fig = plt.figure(figsize=(20, 12))
gs = GridSpec(3, 4, figure=fig, hspace=0.4, wspace=0.3)

# Top row: Key metrics
ax1 = fig.add_subplot(gs[0, :2])
ax1.bar(range(len(dice_scores)), dice_scores, color=colors, alpha=0.7, edgecolor='black')
ax1.axhline(np.mean(dice_scores), color='blue', linestyle='--', linewidth=2)
ax1.set_title('Dice Scores', fontweight='bold', fontsize=14)
ax1.set_ylabel('Dice Score')
ax1.set_ylim(0, 1)
ax1.grid(alpha=0.3)

ax2 = fig.add_subplot(gs[0, 2:])
ax2.scatter(gt_volumes, pred_volumes, s=100, alpha=0.6, c=dice_scores, cmap='RdYlGn', edgecolors='black')
max_vol = max(gt_volumes.max(), pred_volumes.max())
ax2.plot([0, max_vol], [0, max_vol], 'k--', alpha=0.5)
ax2.set_title(f'Volume Correlation (R²={stats.pearsonr(gt_volumes, pred_volumes)[0]**2:.3f})', 
              fontweight='bold', fontsize=14)
ax2.set_xlabel('GT Volume (cm³)')
ax2.set_ylabel('Pred Volume (cm³)')
ax2.grid(alpha=0.3)

# Middle row: Statistics
ax3 = fig.add_subplot(gs[1, :2])
stats_text = f"""
PERFORMANCE SUMMARY
{'='*40}
Number of Patients: {len(results)}

DICE SCORE:
  Mean:   {np.mean(dice_scores):.3f} ± {np.std(dice_scores):.3f}
  Median: {np.median(dice_scores):.3f}
  Range:  [{np.min(dice_scores):.3f}, {np.max(dice_scores):.3f}]

VOLUME METRICS:
  Mean Abs Error:  {np.mean(np.abs(volume_errors)):.2f} cm³
  Mean Rel Error:  {np.mean(volume_errors_pct):.1f}%
  Correlation:     {stats.pearsonr(gt_volumes, pred_volumes)[0]:.3f}

SEGMENTATION ACCURACY:
  Over-segmented:  {np.sum(volume_errors > 0)}/{len(volume_errors)} patients
  Under-segmented: {np.sum(volume_errors < 0)}/{len(volume_errors)} patients
"""
ax3.text(0.1, 0.5, stats_text, fontsize=11, verticalalignment='center',
         fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
ax3.axis('off')

ax4 = fig.add_subplot(gs[1, 2:])
ax4.hist(dice_scores, bins=10, color='skyblue', alpha=0.7, edgecolor='black')
ax4.axvline(np.mean(dice_scores), color='red', linestyle='--', linewidth=2, label='Mean')
ax4.axvline(np.median(dice_scores), color='green', linestyle=':', linewidth=2, label='Median')
ax4.set_title('Dice Score Distribution', fontweight='bold', fontsize=14)
ax4.set_xlabel('Dice Score')
ax4.set_ylabel('Frequency')
ax4.legend()
ax4.grid(alpha=0.3)

# Bottom row: Best case visualization
best_result = results[best_idx]
tumor_slices = np.where(best_result['ground_truth'].sum(axis=(0, 1)) > 0)[0]
middle_slice = tumor_slices[len(tumor_slices)//2]

ax5 = fig.add_subplot(gs[2, 0])
ax5.imshow(best_result['flair'][:, :, middle_slice].T, cmap='gray', origin='lower')
ax5.set_title('FLAIR', fontweight='bold')
ax5.axis('off')

ax6 = fig.add_subplot(gs[2, 1])
ax6.imshow(best_result['prediction'][:, :, middle_slice].T, cmap='Reds', origin='lower')
ax6.set_title('Prediction', fontweight='bold')
ax6.axis('off')

ax7 = fig.add_subplot(gs[2, 2])
ax7.imshow(best_result['ground_truth'][:, :, middle_slice].T, cmap='Blues', origin='lower')
ax7.set_title('Ground Truth', fontweight='bold')
ax7.axis('off')

ax8 = fig.add_subplot(gs[2, 3])
combined = best_result['prediction'][:, :, middle_slice]*2 + best_result['ground_truth'][:, :, middle_slice]*1
ax8.imshow(combined.T, cmap='viridis', origin='lower')
ax8.set_title(f'Overlay\n(Best: Dice={best_result["dice"]:.3f})', fontweight='bold')
ax8.axis('off')

fig.suptitle('BRATS 3D Tumor Segmentation - Summary Dashboard', fontweight='bold', fontsize=18)
plt.savefig(OUTPUT_BASE / 'summary_dashboard.png', bbox_inches='tight')
plt.close()
print("  ✓ Summary dashboard saved")

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 70)
print("✓ ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
print("=" * 70)
print(f"\nOutput directory: {OUTPUT_BASE}")
print(f"\nGenerated files:")
print(f"  Performance:  4 plots")
print(f"  Statistical:  3 plots")
print(f"  3D Views:     2 plots")
print(f"  Comparison:   2 grids")
print(f"  Slices:       3 plots")
print(f"  Summary:      1 dashboard")
print(f"  TOTAL:        15 visualizations")
print("\n" + "=" * 70)
