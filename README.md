🌊 Micro Water Segmentation (LoveDA)

This repository provides a lightweight semantic segmentation pipeline for detecting water bodies from remote sensing images, based on the LoveDA dataset and a U-Net backbone.

The project is designed for educational / research purposes, especially for coursework or undergraduate thesis experiments.

📌 Project Overview

Task: Binary semantic segmentation (Water vs Background)

Dataset: LoveDA (Urban + Rural scenes)

Model: U-Net

Framework: PyTorch

Goal: Build a complete, reproducible training and inference pipeline for water-body extraction.

📂 Project Structure
micro-water-seg/
│
├── dataset.py              # Dataset loader (LoveDA → binary mask)
├── train.py                # Training script
├── infer_vis.py            # Visualization & inference
├── unet.py                 # U-Net model definition
├── make_dummy_data.py      # (Optional) dummy data generator
├── convert_loveda_to_binary.py
├── .gitignore
└── README.md

🧠 Dataset Description

This project uses the LoveDA dataset, which contains high-resolution remote sensing images from urban and rural environments.

Expected folder structure:
D:\BaiduNetdiskDownload\xinj\
│
├── Train
│   └── Train
│       ├── Urban
│       │   ├── images_png
│       │   └── masks_png
│       └── Rural
│           ├── images_png
│           └── masks_png
│
└── Val
    └── Val
        ├── Urban
        └── Rural

Binary segmentation rule:

Water class ID = 4

Other classes → background

⚙️ Environment Setup
Python version
Python >= 3.8

Required packages
pip install torch torchvision numpy pillow tqdm


(If you use Anaconda, this environment is sufficient.)

🚀 Training
Run training:
python train.py

Default configuration:

Image size: 256 × 256

Train samples: 400

Validation samples: 100

Epochs: 8

Loss: BCE + Dice

Optimizer: Adam

Device: CPU / GPU (auto)

Training logs will be saved to:

outputs/train_log.txt


Model weights:

outputs/unet.pth

👀 Inference & Visualization

To generate prediction visualizations:

python infer_vis.py


This will generate:

outputs/vis/
├── val_000.png
├── val_001.png
├── ...


Each image contains:

[ Original Image | Ground Truth | Prediction ]

📊 Example Results

Typical validation Dice score after ~8 epochs:

Dice ≈ 0.40 – 0.45


This is expected given:

Limited training data

High class imbalance

Lightweight U-Net backbone

🧪 Notes & Tips

Increasing EPOCHS (e.g. 20–30) can improve results.

Increasing training samples improves generalization.

The model uses binary segmentation (water vs background).

Threshold for prediction can be adjusted in infer_vis.py.

📌 Recommended Improvements

Add data augmentation (flip / rotation)

Try deeper U-Net variants

Add Dice + Focal loss

Train with larger image resolution

📎 Citation

If you use this project in academic work, please cite:

This project is developed for educational purposes based on the LoveDA dataset.

✅ Author

Matrix-05
GitHub: https://github.com/Matrix-05
