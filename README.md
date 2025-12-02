# Refined Residual U-Net for Single Image Super-Resolution (SISR)

## 📌 Project Overview

This project implements a Deep Learning model to perform **4x Single Image Super-Resolution (SISR)**. The goal is to take a low-resolution, blurry image and reconstruct a high-resolution version with restored details.

The model is trained on the **DIV2K** dataset (High quality 2K resolution images) and achieves a Peak Signal-to-Noise Ratio (PSNR) of **28.02 dB**, significantly outperforming standard Bicubic interpolation.

## 🖼️ Results

The model successfully restores edge sharpness and reduces blur compared to standard upscaling methods.

### Visual Comparison
<img width="1218" height="407" alt="download (18)" src="https://github.com/user-attachments/assets/fe290770-4800-4d47-92f6-1db70ab5f94a" />
<img width="1218" height="407" alt="download (20)" src="https://github.com/user-attachments/assets/ece6a5b2-e982-4e84-a58b-0a755c71cab0" />

_Note: The model recovers distinct edges (fingernails, skin folds) that are completely lost in the bicubic interpolation._

### Training Performance

The model shows stable convergence, achieving a final validation PSNR of **28.02 dB**.

<p align="center">

<img width="990" height="374" alt="download (17)" src="https://github.com/user-attachments/assets/3080f610-a42f-439c-9279-dc676126eef3" />

</p>

## 🧠 Technical Architecture & Design Choices

To achieve high-fidelity upscaling, this project moves beyond a standard U-Net by implementing several key architectural refinements:

### 1. Global Residual Learning

Instead of forcing the network to generate the entire high-resolution image from scratch (which is difficult), the model learns to predict the **residual** (the difference) between the upscaled input and the ground truth.

- **Benefit:** Faster convergence and easier optimization.
    

### 2. Artifact Suppression (Resize-Convolution)

Standard `Conv2DTranspose` layers often introduce "checkerboard artifacts" due to uneven overlap.

- **Solution:** I replaced Deconvolution with **Resize-Convolution** (`UpSampling2D` + `Conv2D`).
    
- **Result:** This eliminates grid patterns and results in naturally smooth textures.
    

### 3. Combined Loss Function

Optimizing solely for pixel accuracy (MSE/MAE) leads to blurry results. This model uses a composite loss:

- **Pixel Loss (MAE):** Ensures color and structural accuracy.
    
- **Perceptual Loss (VGG19):** Extracts features from `block3_conv4` of a pre-trained VGG network to force the model to respect high-frequency textures and edges.
    

## 🛠️ Installation & Usage

### Prerequisites

```
pip install tensorflow numpy matplotlib
```

### Dataset

The model was trained on the [DIV2K Dataset](https://data.vision.ee.ethz.ch/cvl/DIV2K/ "null").

### Loading the Pre-trained Model

Since the model uses custom loss functions, load it using the following script:

```
import tensorflow as tf
from tensorflow.keras.models import load_model

# Define custom objects needed for loading
def combined_loss(y_true, y_pred):
    return tf.reduce_mean(tf.abs(y_true - y_pred))

def psnr(y_true, y_pred):
    return tf.image.psnr(y_true, y_pred, max_val=1.0)

def ssim(y_true, y_pred):
    return tf.image.ssim(y_true, y_pred, max_val=1.0)

# Load the model
# Download the model from the Releases section or Link provided
model = load_model(
    'best_refined_unet.keras',
    custom_objects={'combined_loss': combined_loss, 'psnr': psnr, 'ssim': ssim},
    safe_mode=False
)

print("Model loaded successfully!")
```


## 📝 License

This project is open-source and available for educational purposes.
