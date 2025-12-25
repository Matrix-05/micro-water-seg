import os
import numpy as np
from PIL import Image

import torch

from dataset import LoveDAWaterBinary
from unet import UNet


def dice_at_threshold(prob, target, thr=0.5, eps=1e-6):
    pred = (prob > thr).float()
    inter = (pred * target).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))
    dice = (2 * inter + eps) / (union + eps)
    return dice.mean().item()


def to_pil_rgb(x3hw):
    # x: torch (3,H,W) in [0,1]
    x = (x3hw.detach().cpu().numpy().transpose(1,2,0) * 255.0).clip(0,255).astype(np.uint8)
    return Image.fromarray(x)


def to_pil_mask(x1hw):
    # x: torch (1,H,W) float 0/1
    x = (x1hw.detach().cpu().numpy().squeeze(0) * 255.0).clip(0,255).astype(np.uint8)
    return Image.fromarray(x, mode="L")


def main():
    # ====== 路径/配置 ======
    LOVEDA_ROOT = r"D:\BaiduNetdiskDownload\xinj"
    WATER_ID = 4
    IMG_SIZE = 256
    VAL_N = 100
    SHOW_N = 10
    SEED = 1

    MODEL_PATH = r"outputs\unet.pth"
    OUT_DIR = r"outputs\vis"
    os.makedirs(OUT_DIR, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    # ====== 数据集（val）=====
    ds = LoveDAWaterBinary(
        loveda_root=LOVEDA_ROOT,
        split="val",
        water_id=WATER_ID,
        max_samples=VAL_N,
        seed=SEED,
        size=IMG_SIZE
    )

    # ====== 模型加载 ======
    model = UNet().to(device)
    sd = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(sd)
    model.eval()

    # ====== 先算不同阈值下的 val dice ======
    thrs = [0.3, 0.4, 0.5, 0.6]
    dices = {t: [] for t in thrs}

    with torch.no_grad():
        for i in range(len(ds)):
            img, msk = ds[i]
            img_b = img.unsqueeze(0).to(device)
            msk_b = msk.unsqueeze(0).to(device)

            prob = torch.sigmoid(model(img_b))

            for t in thrs:
                dices[t].append(dice_at_threshold(prob, msk_b, thr=t))

    print("\nVAL Dice (mean over samples):")
    for t in thrs:
        print(f"  thr={t:.1f} -> dice={float(np.mean(dices[t])):.4f}")

    # ====== 输出可视化（前 SHOW_N 张）=====
    with torch.no_grad():
        for i in range(min(SHOW_N, len(ds))):
            img, gt = ds[i]
            img_b = img.unsqueeze(0).to(device)
            prob = torch.sigmoid(model(img_b)).squeeze(0).cpu()  # (1,H,W)

            pred = (prob > 0.5).float()  # 默认0.5，可按上面结果改成0.4等

            img_pil = to_pil_rgb(img)
            gt_pil = to_pil_mask(gt)
            pr_pil = to_pil_mask(pred)

            # 拼图：原图 | GT | Pred
            W, H = img_pil.size
            canvas = Image.new("RGB", (W*3, H))
            canvas.paste(img_pil, (0, 0))
            canvas.paste(gt_pil.convert("RGB"), (W, 0))
            canvas.paste(pr_pil.convert("RGB"), (W*2, 0))

            out_path = os.path.join(OUT_DIR, f"val_{i:03d}.png")
            canvas.save(out_path)

    print(f"\nSaved {min(SHOW_N, len(ds))} visualizations to: {OUT_DIR}")


if __name__ == "__main__":
    main()
