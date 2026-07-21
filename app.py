import streamlit as st
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import matplotlib.pyplot as plt
from PIL import Image

from model import (
    encoder_decoder,
    down_sample,
    up_sample,
    conv_block,
    Stacked_Unet
)

# ------------------
# Device
# ------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------
# Transform
# ------------------
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ------------------
# Dataset
# ------------------
test_data = ImageFolder(
    root="./new_data/BSD500/images/test",
    transform=transform
)

test_loader = DataLoader(
    test_data,
    batch_size=1,
    shuffle=True
)

# ------------------
# Load model
# ------------------
@st.cache_resource
def load_model():
    model = torch.load(
        "my_denoising_V8_finetuned.pth",
        map_location=device,
        weights_only=False
    )
    model.eval()
    return model

model = load_model()

# ------------------
# Helper Functions
# ------------------
def prepare_image(image):
    image = image.convert("RGB")
    image = transform(image)
    image = image.unsqueeze(0)  # [C,H,W] -> [1,C,H,W]
    return image


def denormalize(img):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3)

    img = img * std + mean
    img = torch.clamp(img, 0, 1)
    return img


# ------------------
# UI
# ------------------
st.title("🧠 Image Denoising using Stacked U-Net")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if st.button("Generate Result 🎲"):

    # ------------------
    # Get image
    # ------------------
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        clean_image = prepare_image(image).to(device)

    else:
        x, _ = next(iter(test_loader))
        clean_image = x.to(device)

    # ------------------
    # Add noise
    # ------------------
    noise_strength = (
        torch.rand(clean_image.size(0), 1, 1, 1)
        .to(device) * 0.5
    )

    noisy_image = clean_image + (
        torch.randn_like(clean_image) * noise_strength
    )

    # ------------------
    # Model inference
    # ------------------
    with torch.no_grad():
        predicted_noise = model(noisy_image)

    denoised_image = noisy_image - predicted_noise

    # ------------------
    # CPU + visualization prep
    # ------------------
    clean_img = clean_image[0].cpu().permute(1, 2, 0)
    noisy_img = noisy_image[0].cpu().permute(1, 2, 0)
    denoised_img = denoised_image[0].cpu().permute(1, 2, 0)

    clean_img = denormalize(clean_img)
    noisy_img = denormalize(noisy_img)
    denoised_img = denormalize(denoised_img)

    # ------------------
    # Plot
    # ------------------
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))

    ax[0].imshow(clean_img)
    ax[0].set_title("Clean")
    ax[0].axis("off")

    ax[1].imshow(noisy_img)
    ax[1].set_title("Noisy")
    ax[1].axis("off")

    ax[2].imshow(denoised_img)
    ax[2].set_title("Denoised")
    ax[2].axis("off")

    st.pyplot(fig)