# 🧠 Stacked U-Net for Image Denoising (PyTorch)

A deep learning project for image denoising using a custom **Stacked U-Net** architecture implemented entirely from scratch in PyTorch.

The model consists of multiple U-Net networks connected sequentially, where each U-Net refines the feature representation produced by the previous stage. Rather than reconstructing the clean image directly, the network is trained to predict the injected Gaussian noise. The final denoised image is obtained by subtracting the predicted noise from the noisy input.
---

# ✨ Features

- Custom **Stacked U-Net** architecture built from scratch
- Multiple U-Net stages connected sequentially
- Residual noise prediction
- Gaussian noise denoising
- Group Normalization + GELU
- TensorBoard visualization
- Streamlit demo
- CUDA acceleration

---

# 🏗️ Architecture

```
                 Noisy Image
                      │
                      ▼
          ┌─────────────────────┐
          │     Stacked U-Net   │
          │                     │
          │  ┌──────────────┐   │
          │  │   U-Net #1   │   │
          │  └──────────────┘   │
          │          │          │
          │          ▼          │
          │  ┌──────────────┐   │
          │  │   U-Net #2   │   │
          │  └──────────────┘   │
          └─────────────────────┘
                      │
                      ▼
          Predicted Gaussian Noise
                      │
                      ▼
      Denoised Image = Noisy − Predicted Noise
```

Each U-Net receives the output of the previous one, enabling progressive feature refinement and improved denoising quality.

---

# 📂 Project Structure

```text
stacked-unet-image-denoising/
│
├── app.py
├── model.py
├── train.ipynb
├── my_denoising_V8_finetuned.pth
├── requirements.txt
│
├── Logs/
│
├── new_data/
│   └── BSD500/
│
├── assets/
│   ├── test/
│   └── tensorboard/
│
└── README.md
```

---

# 📚 Dataset

The model is trained on the **BSD500 (Berkeley Segmentation Dataset)**.

Images are resized to **256×256** before training.

---

# 🧪 Data Augmentation

The following augmentations are applied during training:

* Resize (256×256)
* Random Horizontal Flip
* Random Vertical Flip
* Random Rotation (15°)
* ImageNet Normalization

---

# ⚙️ Training Configuration

| Parameter        | Value          |
| ---------------- | -------------- |
| Model            | Stacked U-Net  |
| Number of U-Nets | 2              |
| Image Size       | 256 × 256      |
| Batch Size       | 8              |
| Optimizer        | AdamW          |
| Learning Rate    | 1e-4           |
| Scheduler        | StepLR         |
| Loss             | L1 + 0.1 × MSE |
| Noise Type       | Gaussian Noise |
| Framework        | PyTorch        |

---

# 🧠 Training Strategy

Instead of reconstructing the clean image directly, the model predicts the injected Gaussian noise.

Training objective:

```
Predicted Noise ≈ Ground Truth Noise
```

The final denoised image is obtained using:

```
Denoised Image = Noisy Image − Predicted Noise
```

This residual learning strategy often converges faster and produces sharper reconstruction results.

---

# 🚀 Running the Streamlit App

```bash
streamlit run app.py
```

The application allows you to:

* Upload your own image
* Inject random Gaussian noise
* Predict the noise using the trained model
* Visualize the denoised result

---

# 📸 Results

## Example using single U-net

![](assets/test/output2.png)

---

## Example 2 using-stacked

![](assets/test/image4.png)

---

## Example 3 using-stacked

![](assets/test/image2.png)

---

# 📈 TensorBoard

## Average Training Loss

![](assets/tensorboard/avg_loss.png)

---

## Model Graph

![](assets/tensorboard/unet_graph.png)

---

# 🛠️ Future Improvements

* Mixed Precision Training (AMP)
* Residual Stacked U-Net
* Attention Gates
* Perceptual Loss (VGG)
* SSIM Loss
* PSNR & SSIM Evaluation
* Diffusion-based Denoising
* Multi-scale Feature Fusion
* Larger Training Dataset
* ONNX / TorchScript Export
* Model Quantization for Faster Inference


---

# 📦 Requirements

```bash
pip install -r requirements.txt
```

---

# 👨‍💻 Author

**Ziad Abdelhaliem Teama**

If you found this project useful, consider giving it a ⭐ on GitHub.
