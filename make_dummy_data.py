import os
import numpy as np
import cv2

def make_one(h=256, w=256):
    bg = (np.random.rand(h, w, 3) * 180 + 40).astype(np.uint8)
    bg = cv2.GaussianBlur(bg, (7, 7), 0)

    mask = np.zeros((h, w), dtype=np.uint8)

    center = (np.random.randint(w//4, 3*w//4), np.random.randint(h//4, 3*h//4))
    axes = (np.random.randint(w//10, w//4), np.random.randint(h//12, h//5))
    angle = np.random.randint(0, 180)

    cv2.ellipse(mask, center, axes, angle, 0, 360, 255, -1)

    water = bg.copy()
    water[..., 0] = np.clip(water[..., 0] + 30, 0, 255)
    water[..., 1] = np.clip(water[..., 1] - 20, 0, 255)
    water[..., 2] = np.clip(water[..., 2] - 20, 0, 255)
    bg[mask == 255] = water[mask == 255]

    return bg, mask

def main():
    os.makedirs("data/images", exist_ok=True)
    os.makedirs("data/masks", exist_ok=True)

    for i in range(200):
        img, msk = make_one()
        cv2.imwrite(f"data/images/{i:04d}.png", img)
        cv2.imwrite(f"data/masks/{i:04d}.png", msk)

    print("OK: created 200 samples in data/images and data/masks")

if __name__ == "__main__":
    main()
