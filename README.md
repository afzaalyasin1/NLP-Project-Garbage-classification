# Smart Waste Classification using Deep Learning

## Project Overview

I implemented and compared three different Convolutional Neural Network (CNN) architectures to classify garbage into six categories: **Cardboard, Glass, Metal, Paper, Plastic, and Trash**. My goal was to identify the most efficient model for a real-world "Smart Recycling Bin" application.

## Dataset

* **Source:** [Garbage Classification Dataset on Kaggle](https://www.kaggle.com/asdasdasasdas/garbage-classification)
* **Classes:** 6 (Cardboard, Glass, Metal, Paper, Plastic, Trash)
* **Total Images:** ~2,500
* **Split:** 80% Training, 20% Validation

---

## Methodology & Design Choices

### 1. Data Preprocessing & Augmentation

To prevent overfitting and simulate real-world conditions, I applied the following augmentations using `ImageDataGenerator`:

* **Rescaling (1./255):** Normalizes pixel values to the [0,1] range for faster convergence.
* **Rotation Range (30°):** *Reasoning:* Trash items often land in bins in random orientations.
* **Zoom & Shear (20%):** *Reasoning:* Simulates varying distances from the camera and camera angles.
* **Horizontal Flip:** *Reasoning:* A bottle or can implies the same class regardless of facing left or right.
* **Exclusion of Vertical Flip:** *Reasoning:* I avoided vertical flips because gravity dictates that items generally sit at the bottom of a bin; completely inverted objects might confuse the model regarding "up" vs. "down" in a container context.

### 2. Hyperparameter Configuration

* **Batch Size: 32**
* *Reasoning:* I selected this as a trade-off between computational efficiency (fitting in GPU memory) and training stability.

* **Optimizer: Adam (Learning Rate = 0.001)**
* *Reasoning:* I chose Adam for its adaptive learning rate capabilities, which generally allow for faster convergence on image classification tasks compared to standard SGD.

* **Input Shape: (224, 224, 3)**
* *Reasoning:* I used this standard resolution for pretrained models, allowing seamless transfer learning without aggressive downsampling.

---

## Model Architectures

I implemented and compared three distinct models:

### Model 1: Custom CNN (Baseline)

* **Architecture:** A sequential stack of 3 Convolutional blocks (Conv2D + MaxPooling + BatchNormalization), followed by a Flatten layer and Dense layers.
* **Purpose:** I used this model to establish a performance baseline and verify whether a model trained from scratch could learn identifying features from a small dataset.

### Model 2: MobileNetV2 (Transfer Learning)

* **Pretrained Weights:** ImageNet
* **Architecture:** I froze the base layers and added a custom classification head (GlobalAveragePooling -> Dense 128 -> Dropout -> Output).
* **Purpose:** I used this model to test whether a lightweight, efficient architecture designed for mobile devices could leverage pretrained features for higher accuracy.

### Model 3: ResNet50 (Transfer Learning)

* **Pretrained Weights:** ImageNet
* **Architecture:** Similar to MobileNetV2, utilizing "Residual Blocks" (skip connections). I froze the base layers.
* **Purpose:** I investigated whether a deeper and more complex architecture would yield better results or suffer from overfitting/instability on a small dataset.

---

## Results & Analysis

| Model | Best Val Accuracy | Training Behavior | Key Observation |
| --- | --- | --- | --- |
| **Custom CNN** | **~55%** | Slow, steady improvement | Limited capacity; struggled to distinguish fine textures (e.g., Plastic vs. Glass). |
| **MobileNetV2** | **~81%** | Fast convergence, stable | **The Best Model.** Effectively transferred ImageNet knowledge to garbage classes. |
| **ResNet50** | **~39%** | Highly unstable (jagged loss) | **Failed to generalize.** Likely too complex (over-parameterized) for the dataset size, leading to optimization difficulties. |

### 🔍 Error Analysis (Confusion Matrix)

Using my best model, I identified common misclassifications:

* **Plastic vs. Glass:** The model frequently confused clear plastic bottles with glass bottles due to shared visual properties (transparency, reflection).
* **Cardboard vs. Paper:** Overlap occurred due to similar fibrous textures and matte finishes.
* **Trash:** This was the lowest accuracy class, likely because "trash" is an ill-defined category containing a mix of diverse objects.

### Interpretability (GradCAM)

I implemented **GradCAM** (Gradient-weighted Class Activation Mapping) to visualize the model's focus. The heatmaps confirmed that the model attended to relevant object features—such as the crinkles on a plastic bottle or the corrugation of cardboard—rather than background noise. This helped validate the model's reliability.

---

## Conclusion

This project demonstrates that **Transfer Learning with MobileNetV2** is the optimal strategy for waste classification on this dataset.

1. **Efficiency Wins:** MobileNetV2 achieved ~81% accuracy, significantly outperforming the Custom CNN (~55%) and ResNet50 (~39%).
2. **Complexity vs. Data Size:** The poor performance of ResNet50 highlighted that "deeper is not always better." On smaller datasets, massive models can struggle to find a stable minimum, whereas lightweight models like MobileNetV2 generalize more effectively.
3. **Real-World Application:** The success of MobileNetV2 suggests that I could feasibly deploy a "Smart Bin" system on edge devices (like Raspberry Pi or mobile phones) with high accuracy and low latency.

---

## How to Run

1. **Install Dependencies:** `pip install tensorflow matplotlib seaborn sklearn numpy opencv-python`
2. **Dataset:** Ensure the dataset is structured in folders by class (`dataset/train/cardboard`, etc.).
3. **Run Notebook:** Execute the cells in order. The notebook will:

* Preprocess data.
* Train all 3 models.
* Generate plots and confusion matrices.
* Display GradCAM visualizations.