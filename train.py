import os
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import LoveDAWaterBinary
from unet import UNet


def set_seed(seed=0):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dice_loss_from_logits(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2, 3))
    union = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = (2 * inter + eps) / (union + eps)
    return 1.0 - dice.mean()


def dice_score(prob, target, eps=1e-6):
    pred = (prob > 0.5).float()
    inter = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2 * inter + eps) / (union + eps)
    return dice.mean().item()


def main():
    # ===== 你现在的配置 =====
    LOVEDA_ROOT = r"D:\BaiduNetdiskDownload\xinj"
    WATER_ID = 4

    TOTAL_N = 500
    TRAIN_N = 400
    VAL_N = 100

    IMG_SIZE = 256
    BATCH_SIZE = 4
    EPOCHS = 8          # ✅ 比5稍多一点，让它更容易学出来（CPU还扛得住）
    LR = 1e-3
    SEED = 0
    NUM_WORKERS = 0     # Windows/CPU 稳定

    # BCE + Dice 权重
    W_BCE = 1.0
    W_DICE = 1.0

    # ✅ 过滤“无水体”样本的阈值（0.2% 水像素）
    MIN_WATER_RATIO = 0.002

    assert TRAIN_N + VAL_N == TOTAL_N

    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    os.makedirs("outputs", exist_ok=True)
    log_path = os.path.join("outputs", "train_log.txt")

    # ✅ 训练集：过滤全黑GT，让模型一定看到“有水”的样本
    train_ds = LoveDAWaterBinary(
        loveda_root=LOVEDA_ROOT,
        split="train",
        water_id=WATER_ID,
        max_samples=TRAIN_N,
        seed=SEED,
        size=IMG_SIZE,
        filter_empty=True,
        min_water_ratio=MIN_WATER_RATIO
    )

    # ✅ 验证集：建议也过滤一点点，否则很多全黑图会把 dice “虚高”
    val_ds = LoveDAWaterBinary(
        loveda_root=LOVEDA_ROOT,
        split="val",
        water_id=WATER_ID,
        max_samples=VAL_N,
        seed=SEED + 1,
        size=IMG_SIZE,
        filter_empty=True,
        min_water_ratio=MIN_WATER_RATIO
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    print("train samples:", len(train_ds), "val samples:", len(val_ds))

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"device={device}\n")
        f.write(f"LOVEDA_ROOT={LOVEDA_ROOT}\n")
        f.write(f"WATER_ID={WATER_ID}\n")
        f.write(f"filter_empty=True, min_water_ratio={MIN_WATER_RATIO}\n")
        f.write(f"train={len(train_ds)}, val={len(val_ds)}\n")
        f.write(f"img_size={IMG_SIZE}, batch={BATCH_SIZE}, epochs={EPOCHS}, lr={LR}\n")
        f.write(f"loss = {W_BCE}*BCEWithLogits + {W_DICE}*DiceLoss\n\n")

    model = UNet().to(device)
    bce_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")

        running_loss = 0.0
        nb = 0

        for img, msk in pbar:
            img, msk = img.to(device), msk.to(device)

            logits = model(img)
            loss_bce = bce_fn(logits, msk)
            loss_dice = dice_loss_from_logits(logits, msk)
            loss = W_BCE * loss_bce + W_DICE * loss_dice

            opt.zero_grad()
            loss.backward()
            opt.step()

            running_loss += float(loss.item())
            nb += 1
            pbar.set_postfix(loss=float(loss.item()), bce=float(loss_bce.item()), dice=float(loss_dice.item()))

        train_loss = running_loss / max(1, nb)

        model.eval()
        dices = []
        with torch.no_grad():
            for img, msk in val_loader:
                img, msk = img.to(device), msk.to(device)
                prob = torch.sigmoid(model(img))
                dices.append(dice_score(prob, msk))

        val_dice = sum(dices) / max(1, len(dices))

        msg = f"epoch {epoch}: train_loss={train_loss:.4f}  val_dice={val_dice:.4f}"
        print(msg)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

        torch.save(model.state_dict(), "outputs/unet.pth")

    print("Training finished.")
    print("model saved to outputs/unet.pth")
    print("log saved to outputs/train_log.txt")


if __name__ == "__main__":
    main()
