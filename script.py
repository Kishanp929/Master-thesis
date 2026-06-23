import os
import random
import string

# --- Change this to your folder path ---
base_path = "./output_images"

# --- Helper: generate random folder name ---
def random_name(length=8):
    return ''.join(random.choices(string.ascii_lowercase + string.digits, k=length))

# --- Step 1: Get all folder names ---
folders = [f for f in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, f))]
folders.sort()

# --- Step 2: Temporarily rename any numeric folders (to avoid conflicts) ---
for folder in folders:
    if folder.isdigit():  # folder name is numeric (e.g., "1", "23", etc.)
        temp_name = f"tmp_{random_name()}"
        old_path = os.path.join(base_path, folder)
        new_path = os.path.join(base_path, temp_name)
        os.rename(old_path, new_path)
        print(f"Renamed numeric folder '{folder}' -> '{temp_name}'")

# --- Step 3: Refresh folder list after temporary renaming ---
folders = [f for f in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, f))]
folders.sort()

# --- Step 4: Rename everything to 1..n ---
for i, folder in enumerate(folders, start=1):
    old_path = os.path.join(base_path, folder)
    new_path = os.path.join(base_path, str(i))
    os.rename(old_path, new_path)
    print(f"Renamed '{folder}' -> '{i}'")

print("✅ All folders renamed cleanly from 1 to n!")
