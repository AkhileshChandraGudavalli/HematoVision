# 🩸 HematoVision – Blood Smear Analysis & Cell Classification

## 📌 Overview

HematoVision is a deep learning-based application designed to analyze microscopic blood smear images and classify white blood cells using the ResNet50 convolutional neural network architecture.

The project aims to support automated blood cell identification through image classification, demonstrating the application of deep learning and computer vision in healthcare.

## 🎯 Objectives

- Automate the classification of white blood cells from microscopic images.
- Apply deep learning techniques to medical image analysis.
- Develop a user-friendly web application for image-based prediction.
- Explore technology-assisted approaches to early disease screening.

## ✨ Key Features

- **Image Classification:** Classifies blood smear images into four white blood cell categories.
- **Deep Learning:** Utilizes the ResNet50 architecture for image classification.
- **Web Application:** Provides an interface for image uploads and predictions using Flask.
- **Automated Prediction:** Generates a predicted blood cell category from the uploaded image.

## 🔬 Blood Cell Classification

The model identifies four types of white blood cells:

| Cell Type | Description |
|---|---|
| Eosinophils | White blood cells involved in immune responses |
| Lymphocytes | Cells responsible for adaptive immune responses |
| Monocytes | White blood cells involved in immune defense |
| Neutrophils | White blood cells that help fight infections |

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Deep Learning Model:** ResNet50
- **Backend Framework:** Flask
- **Domain:** Medical Image Analysis
- **Concepts:** Deep Learning, Image Classification, Computer Vision

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/AkhileshChandraGudavalli/HematoVision.git
```

### 2. Navigate to the Project Directory

```bash
cd HematoVision
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
python app.py
```

Open the local Flask URL displayed in your terminal to access the application.

## 📂 Project Workflow

1. Upload a microscopic blood smear image.
2. Process the uploaded image.
3. Pass the image to the trained ResNet50 model.
4. Generate the predicted blood cell category.
5. Display the classification result through the Flask application.

## 🚀 Future Enhancements

- Improve classification performance through model optimization.
- Expand the dataset for better model generalization.
- Enhance the user interface and prediction reporting.
- Explore additional image analysis techniques.

## ⚠️ Disclaimer

HematoVision is an educational project developed for learning and experimentation in deep learning and medical image analysis. It is not a clinically validated diagnostic system and should not replace professional medical examination.

## 👨‍💻 Developer

**Akhilesh Gudavalli**

GitHub: [AkhileshChandraGudavalli](https://github.com/AkhileshChandraGudavalli)

Project: [HematoVision](https://github.com/AkhileshChandraGudavalli/HematoVision)

---

⭐ If you find this project interesting, consider starring the repository!
