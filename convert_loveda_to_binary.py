import os
from pathlib import Path
import cv2
import numpy as np

# ====== 你的实际路径 ======
LOVEDA_ROOT = r"D:\BaiduNetdiskDownload\xinj"
OUT_ROOT = r"C:\Users\79086\Desktop\micro-water-seg\data"

OUT_IMAGES = os.path.join(OUT_ROOT, "images")
OUT_MASKS  = os.path.join(OUT_ROOT, "masks")
os.makedirs(OUT_IMAGES, exist_ok=True)
os.makedirs(OUT_MASKS,  exist_ok=True)

# water 类编号：先用 3；如果全黑改成 4 再跑一次
WATER_CLASS_IDS = {3}

def collect_pairs(root):
    pairs = []
    for split in ["Train", "Val"]:
        split_dir = Path(root) / split / split
        for scene in ["Urban", "Rural"]:
            base = split_dir / scene
            img_dir = base / "images_png"
            mask_dir = base / "masks_png"

            if not img_dir.exists():
                continue

            for img_path in img_dir.glob("*.png"):
                mask_path = mask_dir / img_path.name
                if mask_path.exists():
                    pairs.append((img_path, mask_path))
    return pairs

def main():
    pairs = collect_pairs(LOVEDA_ROOT)
    print(f"Found {len(pairs)} image-mask pairs.")

    if len(pairs) == 0:
        print("ERROR: No pairs found. Check LOVEDA_ROOT path.")
        return

    idx = 0
    for img_path, mask_path in pairs:
        img = cv2.imread(str(img_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

        if img is None or mask is None:
            continue

        if len(mask.shape) == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

        bin_mask = np.zeros_like(mask, dtype=np.uint8)
        for cid in WATER_CLASS_IDS:
            bin_mask[mask == cid] = 255

        name = f"{idx:06d}.png"
        cv2.imwrite(os.path.join(OUT_IMAGES, name), img)
        cv2.imwrite(os.path.join(OUT_MASKS,  name), bin_mask)

        if idx % 200 == 0:
            print(f"Processed {idx} samples")

        idx += 1

    print(f"\nDONE. Total exported samples: {idx}")
    print("Images ->", OUT_IMAGES)
    print("Masks  ->", OUT_MASKS)
    print("If masks are all black, change WATER_CLASS_IDS to {4} and rerun.")

if __name__ == "__main__":
    main()
