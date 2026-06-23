import os
import shutil

# Paths
source_dir = r"D:\data IDD\123\all_data"
target_base = r"D:\POC-results\Images_for_results"

# Allowed image extensions
image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Get list of folders in target directory
target_folders = [f for f in os.listdir(target_base) if os.path.isdir(os.path.join(target_base, f))]

for folder_name in target_folders:
    # Check if corresponding image exists in source_dir
    for ext in image_exts:
        image_path = os.path.join(source_dir, folder_name + ext)
        if os.path.exists(image_path):
            dest_folder = os.path.join(target_base, folder_name)
            dest_path = os.path.join(dest_folder, os.path.basename(image_path))
            
            # Copy the image
            shutil.copy2(image_path, dest_path)
            print(f"Copied: {image_path} → {dest_path}")
            break  # Move to next folder once image is copied
    else:
        print(f"No image found for folder: {folder_name}")

print("✅ Copying complete.")
