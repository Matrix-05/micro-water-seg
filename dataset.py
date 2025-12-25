import os
from pathlib import Path
import random
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset


class WaterSegDataset(Dataset):
    """
    旧的本地二值数据读取类（保留不动，避免你项目别的地方引用报错）
    """
    def __init__(self, img_dir, mask_dir, size=256):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.size = size
        self.names = sorted(os.listdir(img_dir))

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        img_path = os.path.join(self.img_dir, name)
        msk_path = os.path.join(self.mask_dir, name)

        img = Image.open(img_path).convert("RGB").resize((self.size, self.size))
        msk = Image.open(msk_path).convert("L").resize((self.size, self.size))

        img = np.array(img).astype(np.float32) / 255.0
        msk = (np.array(msk) > 127).astype(np.float32)  # 0/1

        img = torch.from_numpy(img).permute(2, 0, 1)     # (C,H,W)
        msk = torch.from_numpy(msk).unsqueeze(0)          # (1,H,W)
        return img, msk


class LoveDAWaterBinary(Dataset):
    r"""
    直接读取 LoveDA 原始结构（你现在的结构就是这种）：
      D:\BaiduNetdiskDownload\xinj\Train\Train\{Urban,Rural}\images_png
      D:\BaiduNetdiskDownload\xinj\Train\Train\{Urban,Rural}\masks_png
    Val 同理。

    关键改动（你要求的）：
    - 会把多类 mask 转为二分类：water_id=1，其余=0
    - 支持过滤掉 GT 全黑的样本（无水体图），避免模型学成全背景
    - 支持 max_samples 抽样（例如训练400张、验证100张）
    """

    def __init__(
        self,
        loveda_root,
        split="train",
        water_id=4,
        max_samples=400,
        seed=0,
        size=256,
        filter_empty=True,     # ✅ 过滤全黑GT
        min_water_ratio=0.002  # ✅ 水体像素比例阈值（0.2%）
    ):
        self.loveda_root = Path(loveda_root)
        self.split = split.lower()  # train / val
        self.water_id = int(water_id)
        self.size = int(size)

        self.filter_empty = bool(filter_empty)
        self.min_water_ratio = float(min_water_ratio)

        split_name = "Train" if self.split == "train" else "Val"
        base = self.loveda_root / split_name / split_name

        pairs = []
        for scene in ["Urban", "Rural"]:
            img_dir = base / scene / "images_png"
            msk_dir = base / scene / "masks_png"
            if not img_dir.exists():
                continue
            for img_path in img_dir.glob("*.png"):
                mask_path = msk_dir / img_path.name
                if mask_path.exists():
                    pairs.append((img_path, mask_path))

        # 固定随机打乱，保证可复现
        rnd = random.Random(seed)
        rnd.shuffle(pairs)

        # ✅ 过滤全黑GT：先快速扫一遍 mask（只读mask，速度可接受）
        if self.filter_empty:
            filtered = []
            for img_path, mask_path in pairs:
                m = np.array(Image.open(mask_path))  # H,W 类别编码
                water = (m == self.water_id)
                ratio = float(water.mean())
                if ratio >= self.min_water_ratio:
                    filtered.append((img_path, mask_path))
            pairs = filtered

        # 截断到 max_samples
        if max_samples is not None:
            pairs = pairs[:int(max_samples)]

        if len(pairs) == 0:
            raise RuntimeError(
                f"[LoveDAWaterBinary] 过滤后样本为0！请检查 water_id={self.water_id} 是否正确，"
                f"或把 min_water_ratio 调小（例如 0.0005），或 filter_empty=False。"
            )

        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]

        # 读图并 resize
        img = Image.open(img_path).convert("RGB").resize((self.size, self.size), Image.BILINEAR)
        mask = Image.open(mask_path).resize((self.size, self.size), Image.NEAREST)

        img = np.array(img).astype(np.float32) / 255.0   # H,W,3
        mask = np.array(mask)                            # H,W 类别

        # 二值化：water=1 else 0
        mask = (mask == self.water_id).astype(np.float32)

        img = torch.from_numpy(img).permute(2, 0, 1)     # 3,H,W
        mask = torch.from_numpy(mask).unsqueeze(0)        # 1,H,W

        return img, mask
