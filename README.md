# CellVision AI

**CellVision AI** is an original Deep Learning and Healthcare Computer Vision project by **V. Sharmila**. It classifies blood cell microscopy images using transfer learning, image augmentation, model evaluation reports, and Grad-CAM explainability through a Streamlit web UI.

This project is inspired by the broad idea of white blood cell image classification, but it has been rebuilt with a new architecture, new branding, a new project structure, EfficientNet/ResNet transfer learning, Grad-CAM visualization, a Streamlit upload interface, and an expanded blood-cell class taxonomy.

## Author

- **Name:** V. Sharmila
- **GitHub:** [Sharmila2002sharmila](https://github.com/Sharmila2002sharmila)
- **Email:** sharmilasharmila9498@gmail.com

## Project Type

- Deep Learning
- Computer Vision
- Medical Image Classification
- Healthcare AI

## Key Features

- EfficientNetB0 transfer-learning classifier by default
- Optional EfficientNetB3 and ResNet50 backbones
- Medical image augmentation pipeline
- Frozen-backbone training and fine-tuning workflow
- Grad-CAM heatmap visualization
- Streamlit image upload and prediction UI
- Expanded class support beyond basic WBC classes
- Evaluation metrics export
- Training history export
- Professional model card and medical safety note

## Supported Cell Classes

- Neutrophil
- Lymphocyte
- Monocyte
- Eosinophil
- Basophil
- Immature granulocyte
- Platelet
- Erythroblast

## Tech Stack

- Python
- TensorFlow and Keras
- EfficientNet / ResNet transfer learning
- Streamlit
- OpenCV
- NumPy and Pandas
- Scikit-learn
- Matplotlib, Seaborn, and Plotly

## Project Structure

```text
CellVisionAI/
  app/
    streamlit_app.py             # Web UI for upload, prediction, and Grad-CAM
  configs/
    model_config.yaml            # Training and class configuration
  src/
    data/
      pipeline.py                # Dataset loading and image augmentation
    models/
      model_factory.py           # EfficientNet/ResNet model creation
      train.py                   # Training and fine-tuning pipeline
      evaluate.py                # Metrics and confusion matrix export
      predict.py                 # Image prediction helper
    visualization/
      gradcam.py                 # Grad-CAM heatmap generation
    utils/
      config.py                  # YAML config loader
  docs/
    model-card.md
  artifacts/                     # Trained model files, ignored by Git
  reports/                       # Evaluation reports, ignored by Git
  sample_images/
  requirements.txt
  README.md
```

## Dataset Format

Place your dataset in this folder structure:

```text
data/train/
  neutrophil/
  lymphocyte/
  monocyte/
  eosinophil/
  basophil/
  immature_granulocyte/
  platelet/
  erythroblast/
```

Each class folder should contain microscopy images in JPG, JPEG, or PNG format.

## Setup Instructions

Create and activate a virtual environment:

```bash
cd "D:\Full Stack project\CellVisionAI"
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python -m src.models.train
```

Evaluate the model:

```bash
python -m src.models.evaluate
```

Run the web app:

```bash
streamlit run app/streamlit_app.py
```

Open:

```text
http://localhost:8501
```

## How It Works

1. Blood cell images are loaded from class-labeled folders.
2. Augmentations are applied, including flips, rotations, zoom, contrast, brightness, and Gaussian noise.
3. A pretrained EfficientNet or ResNet backbone extracts visual features.
4. A custom classification head predicts the blood cell class.
5. The model is trained in two stages: frozen backbone and fine-tuning.
6. Evaluation exports classification metrics and confusion matrix data.
7. The Streamlit app accepts an uploaded image and returns top predictions.
8. Grad-CAM highlights regions that influenced the prediction.

## Medical Safety Note

CellVision AI is an educational portfolio project. It is not a clinical diagnostic system and must not be used for medical decisions without expert validation, regulatory review, calibrated testing, and clinical oversight.

## Fresh GitHub Upload Commands

Create an empty GitHub repository named `CellVision-AI`, then run:

```bash
cd "D:\Full Stack project\CellVisionAI"

git init
git branch -M main
git config user.name "V. Sharmila"
git config user.email "sharmilasharmila9498@gmail.com"

git add .
git commit -m "Initial commit for CellVision AI"

git remote add origin https://github.com/Sharmila2002sharmila/CellVision-AI.git
git push -u origin main
```

## Deployment Options

### Streamlit Community Cloud

Best for a portfolio demo.

1. Push this repository to GitHub.
2. Go to Streamlit Community Cloud.
3. Select `Sharmila2002sharmila/CellVision-AI`.
4. Set main file path to `app/streamlit_app.py`.
5. Deploy.

### Hugging Face Spaces

Good for healthcare AI demos.

- Create a Streamlit Space.
- Upload this repo.
- Add a model card and sample images.

### Render

Useful for a public hosted app with more infrastructure control.

- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app/streamlit_app.py --server.port $PORT --server.address 0.0.0.0`

## Additional Medical AI Feature Ideas

- Add segmentation before classification to isolate nucleus and cytoplasm.
- Add uncertainty estimation and confidence calibration.
- Add out-of-distribution detection for blurry or non-cell images.
- Add stain normalization for different microscope setups.
- Add class activation comparison between EfficientNet and ResNet.
- Add report generation for hematology review.
- Add active learning workflow for expert-labeled corrections.
- Add dataset bias analysis by microscope source and stain type.
- Add model versioning with MLflow.
- Add DICOM or whole-slide-image support for larger pathology workflows.

## Portfolio Presentation Tips

- Include screenshots of the Streamlit app, Grad-CAM heatmaps, and evaluation charts.
- Add a short demo video showing upload, prediction, and explainability.
- Explain that the project is educational and not a medical device.
- Highlight transfer learning, augmentation, Grad-CAM, and model evaluation.
- Add a `reports/` sample after training with confusion matrix and classification report.
- Include a clean architecture diagram in the README or docs.

## Originality Note

CellVision AI is a new project authored for V. Sharmila. It does not copy the original repository history, author branding, notebook structure, or base CNN implementation. It uses a new package layout, transfer-learning model pipeline, Grad-CAM module, Streamlit UI, expanded classes, and professional documentation.
