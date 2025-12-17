# 📘 Medicinal Leaf Recognition using Deep Learning

## 🧠 Project Overview
This project implements a **Deep Learning–based medicinal leaf classification system** using Convolutional Neural Networks (CNNs) and Transfer Learning.  
The model is trained on leaf images to automatically identify different **medicinal plant species**.

This system can assist **students, researchers, agriculturists, and botanists** in recognizing medicinal plants efficiently from images.

---

## 📦 Dataset
The dataset used in this project is hosted on **Google Drive**.

🔗 **Dataset Link:**  
https://drive.google.com/file/d/1bjIRVoKMGjX1kPG-rlF-GyKGipqZfOTG/view?usp=sharing

### 📁 Dataset Structure
- Images of medicinal leaves  
- Multiple plant species (classes)  
- Folder-wise class separation  
- Used for:
  - Training  
  - Validation  
  - Testing  

---

## 🧪 Methodology

### 1️⃣ Data Loading & Exploration
- Load images from dataset directories
- Visualize sample images
- Analyze class distribution

---

### 2️⃣ Image Preprocessing
- Resize images to a fixed dimension (e.g., **224×224** or **299×299**)
- Normalize pixel values
- Apply optional data augmentation:
  - Rotation
  - Flipping
  - Zooming

---

### 3️⃣ Model Building
- Implement a **Transformer-based deep learning model** for image classification
- Use the **Swin Transformer (Shifted Window Transformer)** architecture for feature extraction
- Swin Transformer captures both:
  - Local features using window-based self-attention  
  - Global context using shifted window mechanism
- Fine-tune the pretrained Swin Transformer model for **medicinal leaf classification**

**Why Swin Transformer?**
- Hierarchical feature representation
- Better scalability for high-resolution images
- Strong performance compared to traditional CNNs
- Efficient computation using shifted window attention

**Example:**
```python
from timm import create_model

model = create_model(
    "swin_base_patch4_window7_224",
    pretrained=True,
    num_classes=num_classes
)
```
### 4️⃣ Training & Validation
- Compile the model using:
  - **Optimizer:** Adam  
  - **Loss Function:** Categorical Crossentropy  
- Train the model on the training dataset
- Validate the model using the validation split

**Evaluation Metrics:**
- Accuracy  
- Loss  

---

### 5️⃣ Model Evaluation
- Evaluate the trained model on the test dataset
- Plot the following graphs:
  - Training vs Validation Accuracy  
  - Training vs Validation Loss  
- Generate:
  - Confusion Matrix  
  - Class-wise performance report  

---

## 🚀 How to Use

### 💻 Local Setup

#### 1️⃣ Clone the Repository
```bash
git clone https://github.com/arun2401/Medicinal-Leaf-Recognition-DL-
cd Medicinal-Leaf-Recognition-DL-
```
#### 2️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```
#### 3️⃣ Download Dataset
- Download the dataset using the provided link
- Extract the dataset
- Place it inside a directory (e.g., /data)

#### 4️⃣ Run the Notebook
- Open medicinal_Leaf_project.ipynb in:
  - Jupyter Notebook or
  - Google Colab
- Run all cells sequentially to train and evaluate the model

## 📊 Results
The Swin Transformer–based model achieved **excellent performance** on the medicinal leaf classification task.

✔️ High classification accuracy  
✔️ Smooth loss convergence  
✔️ Clear confusion matrix visualization  

### 🔢 Performance Metrics
- **Training Accuracy:** 99.91%  
- **Testing Accuracy:** 99.87%  

These results demonstrate the effectiveness of the **Swin Transformer architecture** in learning discriminative features from medicinal leaf images.

---


---

## 🛠 Dependencies
Main libraries used in this project:

```text
tensorflow
keras
numpy
pandas
opencv-python
matplotlib
scikit-learn
tqdm
```
---

## 🧩 Future Enhancements
🔹 Apply advanced data augmentation techniques  
🔹 Experiment with EfficientNet or Vision Transformers  
🔹 Deploy the trained model using Flask or Streamlit  
🔹 Enable real-time medicinal leaf prediction via camera  

---

## 📝 Author
**Addaguri Arun Kumar**

