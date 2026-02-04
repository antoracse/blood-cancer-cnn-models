#  Blood Cell Cancer Classification using Deep Learning

This repository presents a complete deep learning pipeline for **Acute Lymphoblastic Leukemia (ALL) subtype classification**, covering model training, evaluation, and real-time deployment.

This project was originally developed as a **Final Year Undergraduate Thesis** and was later **extended for conference submission** by incorporating additional deep learning architectures and comparative analysis.

All experimental results reported in the notebook have been preserved **without post-submission modification**, ensuring academic integrity and reproducibility.

---

##  Repository Structure
```

BLOOD-CANCER-CNN-MODELS/
│
├── images/                          # Preview images 
│
├── models/ # Trained model artifacts (ignored in GitHub)
├── notebook/ # Training & evaluation notebook
│   ├── blood_cancer.ipynb           
│   ├── content/
│       ├── Blood cell Cancer [ALL]/ # Raw dataset (ignored in git)
│       ├── train/
│       ├── test/
│
├── web_app/ # Streamlit-based deployment
│ └── app.py
├── run_app.bat # Windows launcher
├── requirements.txt
├── .gitignore
└── README.md

```
---


---

##  Project Evolution (Thesis → Conference)

###  Undergraduate Thesis Phase
- Focused on two core models:
  - VGG16
  - U-Net–inspired shallow classification model
- Emphasis on feasibility and baseline performance for automated ALL classification

###  Conference Extension Phase
- Extended the thesis work by adding three additional architectures:
  - MobileNetV2
  - ResNet50
  - EfficientNetB0
- Conducted comparative performance analysis
- Improved architectural diversity and experimental depth

This evolution transformed the thesis into a **conference-ready research study**.

---

##  Dataset Information

Due to size and ethical considerations related to medical image data, the full dataset is **not hosted** in this GitHub repository.

The dataset consists of microscopic blood cell images organized into the following classes:

- Benign  
- [Malignant] early Pre-B  
- [Malignant] Pre-B  
- [Malignant] Pro-B  

###  Dataset Source

The dataset can be downloaded from the following public academic source:

https://www.kaggle.com/datasets/mohammadamireshraghi/blood-cell-cancer-all-4class

Download it manually and place inside the following folder:  
 `content/Blood cell Cancer [ALL]` 

---

##  Training & Evaluation (Notebook)

**Location:** `notebook/blood_cancer.ipynb`

The notebook includes:
- Dataset preparation and preprocessing
- Model training and validation
- Test-set evaluation
- Comparative performance analysis across architectures

**Important Note**  
The reported notebook accuracy represents **dataset-level performance**, averaged over the test set.

---

## Model Performance Summary (Test Set Accuracy)

The following table summarizes the **dataset-level test accuracy** obtained from the experimental notebook.

| Model Architecture | Test Accuracy (%) |
|--------------------|-------------------|
| VGG16              | ~95%              |
| U-Net Inspired     | ~82%              |
| MobileNetV2        | ~94%              |
| ResNet50           | ~98%              |
| EfficientNetB0     | ~97%              |

**Note:**  
- These values represent **average performance over the test dataset**, as reported in the notebook.  
- They are **not** indicative of single-image inference confidence shown in the web application.

---

##  Deep Learning Models Used

The following architectures were explored to capture diverse morphological and spatial features:

- VGG16  
- MobileNetV2  
- ResNet50  
- EfficientNetB0  
- U-Net–inspired shallow classification model  

This multi-model strategy enables robust comparison and analysis.

---

##  Trained Model Files

Due to GitHub file size limitations, trained model files are not stored directly in this repository.

All trained models are hosted externally and are **automatically downloaded during runtime** using `gdown`, as implemented in the deployment code.

###  Model Download (Google Drive)

https://drive.google.com/drive/folders/1nqvOLD-4ZhkzYvxjE8LoPS8PhRO-lA6Q?usp=sharing

Included models:
- VGG16  
- MobileNetV2  
- ResNet50  
- EfficientNetB0 (training and evaluation only)  
- U-Net–inspired classifier  

---

##  Web Application (Deployment)

**Location:** `web_app/app.py`

A Streamlit-based web application demonstrates **real-time single-image inference**.

### Deployment Characteristics
- Five trained models preserved conceptually
- Safe model loading to avoid architectural mismatch
- Unified preprocessing for consistency
- Per-image predictions displayed for qualitative comparison

**Clarification**  
Single-image predictions may vary across architectures due to overlapping morphological characteristics of ALL subtypes.  
This behavior reflects real-world inference conditions and does not contradict notebook results.

---

##  U-Net Inspired Classification Note

Although U-Net is commonly used for segmentation, this project employs a **U-Net–inspired architecture adapted for image-level classification**.

- Outputs are treated as class probabilities
- No segmentation masks or visual overlays are used
- Inference logic remains consistent with other classifiers

---

##  EfficientNet Deployment Note

EfficientNetB0 was successfully trained and evaluated in the notebook.  
However, its saved artifact was not fully compatible with standalone deployment.

To preserve reproducibility and prevent misleading inference:
- EfficientNet is excluded from live deployment
- Notebook evaluation results remain valid and reported

---

##  Experimental Results Overview

Representative outputs are shown below.  
Complete experimental details are available in the notebook.

<p align="center">
  <img src="images/all_model_accuracy.png" width="350"/>
</p>

##  Web App Preview (app.py)
Below are the screenshots of the deployed app built with Streamlit/Gradio.

<p align="center">
  <img src="images/upload_image.png" width="200"/>
  <img src="images/prediction_output.png" width="400"/>
</p>
---

##  How to Run the Web Application

```bash
pip install -r requirements.txt
cd web_app
streamlit run app.py
## On Windows, run:
run_app.bat
```
##  Reproducibility & Ethics Statement

- No post-submission modification of trained models  
- No artificial tuning during deployment  
- Medical image data not redistributed  
- Transparent handling of deployment limitations  

This project prioritizes academic honesty and methodological rigor.

##  Author

**Antora Akter**  
Department of Computer Science and Engineering


