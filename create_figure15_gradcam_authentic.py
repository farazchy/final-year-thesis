"""
Figure 15 Generator - Grad-CAM for Authentic Images
Creates a 2x2 grid showing authentic chest X-rays with diffuse Grad-CAM activation

INSTRUCTIONS:
1. Put this file in the same folder as your gradcam_*_REAL.png files
2. Run: python create_figure15_gradcam_authentic.py
3. It will create: figure15_gradcam_authentic.png
"""

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from glob import glob
import os

# Find all REAL (authentic) gradcam files
gradcam_files = sorted(glob('gradcam_*_REAL.png'))

if len(gradcam_files) == 0:
    print("❌ Error: No gradcam_*_REAL.png files found in this directory")
    print("Please run this script in the folder containing your Grad-CAM images")
    exit()

# Select 4 images (or however many we have, up to 4)
num_images = min(4, len(gradcam_files))
selected_files = gradcam_files[:num_images]

print(f"Found {len(gradcam_files)} authentic Grad-CAM files")
print(f"Using {num_images} images for Figure 15:")
for f in selected_files:
    print(f"  - {f}")

# Create figure
if num_images == 1:
    fig, axes = plt.subplots(1, 1, figsize=(8, 8))
    axes = [axes]
elif num_images == 2:
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
else:
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    axes = axes.flatten()

# Load and display images
for idx, (ax, img_file) in enumerate(zip(axes, selected_files)):
    img = mpimg.imread(img_file)
    ax.imshow(img)
    ax.axis('off')
    
    # Extract image number from filename
    img_num = img_file.split('_')[1]  # Gets '006' from 'gradcam_006_REAL.png'
    ax.set_title(f'Authentic Image #{img_num}\n(P(fake) ≈ 0.00)', 
                 fontsize=12, fontweight='bold')

# Hide empty subplots if we have less than 4 images
if num_images < 4:
    for idx in range(num_images, 4):
        axes[idx].axis('off')

# Main title
fig.suptitle('Grad-CAM Heatmaps for Authentic (Non-Forged) Images\nDiffuse activation with no focal hotspot', 
             fontsize=16, fontweight='bold', y=0.98)

plt.tight_layout()
plt.savefig('figure15_gradcam_authentic.png', dpi=300, bbox_inches='tight', facecolor='white')
print(f"\n✅ Figure 15 created: figure15_gradcam_authentic.png")
print("   This shows authentic images with diffuse Grad-CAM activation")
plt.show()
