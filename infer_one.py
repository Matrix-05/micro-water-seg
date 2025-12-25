import os
import torch
import numpy as np
from PIL import Image

from unet import UNet

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = UNet().to(device)
    model.load_state_dict(torch.load("outputs/unet.pth", map_location=device))
    model.eval()

    img_path = "data/images/0000.png"
    img = Image.open(img_path).convert("RGB").resize((256, 256))
    x = np.array(img).astype(np.float32) / 255.0
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()

    pred = (prob > 0.5).astype(np.uint8) * 255
    os.makedirs("outputs", exist_ok=True)
    Image.fromarray(pred).save("outputs/pred_0000.png")
    print("saved outputs/pred_0000.png")

if __name__ == "__main__":
    main()
