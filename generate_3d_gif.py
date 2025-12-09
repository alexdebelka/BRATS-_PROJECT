#!/usr/bin/env python3
"""
Generate a rotating 3D GIF visualization of brain tumor segmentation.
Shows prediction vs ground truth for the best-performing patient.
"""

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage import morphology, measure
from skimage.measure import label
import imageio
import os
from pathlib import Path

# Configuration
PATIENT_ID = "BraTS-GLI-02412-100"
BASE_PATH = Path("/Users/alexdebelka/Downloads/BRATS _PROJECT/training_data_additional")
OUTPUT_FILE = Path("/Users/alexdebelka/Downloads/BRATS _PROJECT/tumor_3d_rotation.gif")
NUM_FRAMES = 20  # Reduced for faster generation (18-degree increments)
FRAME_DURATION = 150  # milliseconds per frame

def load_and_segment_patient(patient_id):
    """Load patient data and perform tumor segmentation."""
    print(f"Loading patient {patient_id}...")
    
    patient_dir = BASE_PATH / patient_id
    
    # Load files
    flair_path = patient_dir / f"{patient_id}-t2f.nii.gz"
    t1ce_path = patient_dir / f"{patient_id}-t1c.nii.gz"
    seg_path = patient_dir / f"{patient_id}-seg.nii.gz"
    
    flair_data = nib.load(flair_path).get_fdata()
    t1ce_data = nib.load(t1ce_path).get_fdata()
    seg_data = nib.load(seg_path).get_fdata()
    
    print("  Normalizing data...")
    # Normalize FLAIR
    mask_f = flair_data > 0
    flair_norm = np.zeros_like(flair_data, dtype=np.float32)
    flair_norm[mask_f] = (flair_data[mask_f] - flair_data[mask_f].mean()) / flair_data[mask_f].std()
    
    # Normalize T1ce
    mask_t = t1ce_data > 0
    t1ce_norm = np.zeros_like(t1ce_data, dtype=np.float32)
    t1ce_norm[mask_t] = (t1ce_data[mask_t] - t1ce_data[mask_t].mean()) / t1ce_data[mask_t].std()
    
    # Combine modalities
    combined = np.maximum(flair_norm, t1ce_norm)
    
    print("  Segmenting tumor...")
    # Threshold
    thresh = np.percentile(combined[combined > 0], 72)
    prediction = (combined > thresh)
    
    # Morphological operations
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
    
    # Calculate Dice score
    ground_truth = (seg_data > 0)
    overlap = prediction & ground_truth
    dice = (2 * overlap.sum()) / (prediction.sum() + ground_truth.sum())
    
    print(f"  Dice score: {dice:.3f}")
    
    return prediction, ground_truth, dice

def create_mesh(volume):
    """Create 3D mesh from binary volume using marching cubes."""
    verts, faces, _, _ = measure.marching_cubes(volume, level=0.5)
    return verts, faces

def plot_3d_frame(verts_pred, faces_pred, verts_gt, faces_gt, angle, dice, patient_id):
    """Create a single frame of the 3D visualization at a specific angle."""
    fig = plt.figure(figsize=(8, 6), dpi=80)  # Smaller size and lower DPI for speed
    ax = fig.add_subplot(111, projection='3d')
    
    # Create mesh collections
    # Prediction in red
    pred_mesh = Poly3DCollection(verts_pred[faces_pred], 
                                  alpha=0.6, 
                                  facecolor='red', 
                                  edgecolor='darkred',
                                  linewidth=0.1)
    ax.add_collection3d(pred_mesh)
    
    # Ground truth in blue
    gt_mesh = Poly3DCollection(verts_gt[faces_gt], 
                                alpha=0.4, 
                                facecolor='blue', 
                                edgecolor='darkblue',
                                linewidth=0.1)
    ax.add_collection3d(gt_mesh)
    
    # Set plot limits
    all_verts = np.vstack([verts_pred, verts_gt])
    ax.set_xlim(all_verts[:, 0].min(), all_verts[:, 0].max())
    ax.set_ylim(all_verts[:, 1].min(), all_verts[:, 1].max())
    ax.set_zlim(all_verts[:, 2].min(), all_verts[:, 2].max())
    
    # Set view angle
    ax.view_init(elev=20, azim=angle)
    
    # Labels and title
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(f'{patient_id}\nDice Score: {dice:.3f}\nRed = Prediction | Blue = Ground Truth', 
                 fontsize=12, fontweight='bold')
    
    # Convert plot to image (compatible with macOS backend)
    fig.canvas.draw()
    # Use buffer_rgba which works on all backends
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    w, h = fig.canvas.get_width_height()
    image = buf.reshape(h, w, 4)[:, :, :3]  # Convert RGBA to RGB
    
    plt.close(fig)
    return image

def main():
    """Main function to generate the rotating 3D GIF."""
    print("=" * 60)
    print("3D Tumor Segmentation Visualization Generator")
    print("=" * 60)
    
    # Load and segment
    prediction, ground_truth, dice = load_and_segment_patient(PATIENT_ID)
    
    # Create meshes
    print("\nGenerating 3D meshes...")
    verts_pred, faces_pred = create_mesh(prediction)
    verts_gt, faces_gt = create_mesh(ground_truth)
    print(f"  Prediction mesh: {len(verts_pred)} vertices, {len(faces_pred)} faces")
    print(f"  Ground truth mesh: {len(verts_gt)} vertices, {len(faces_gt)} faces")
    
    # Generate frames
    print(f"\nGenerating {NUM_FRAMES} rotation frames...")
    frames = []
    angles = np.linspace(0, 360, NUM_FRAMES, endpoint=False)
    
    for i, angle in enumerate(angles):
        print(f"  Frame {i+1}/{NUM_FRAMES} (angle: {angle:.1f}°)", end='\r')
        frame = plot_3d_frame(verts_pred, faces_pred, verts_gt, faces_gt, 
                              angle, dice, PATIENT_ID)
        frames.append(frame)
    
    print("\n\nSaving GIF...")
    imageio.mimsave(OUTPUT_FILE, frames, duration=FRAME_DURATION, loop=0)
    
    # Get file size
    file_size_mb = OUTPUT_FILE.stat().st_size / (1024 * 1024)
    
    print("=" * 60)
    print("✓ GIF generated successfully!")
    print(f"  Output file: {OUTPUT_FILE}")
    print(f"  File size: {file_size_mb:.2f} MB")
    print(f"  Frames: {NUM_FRAMES}")
    print(f"  Duration: {NUM_FRAMES * FRAME_DURATION / 1000:.1f} seconds")
    print("=" * 60)

if __name__ == "__main__":
    main()
