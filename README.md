# AI Based Crop Disease Prediction System

Streamlit frontend + Python backend for crop-leaf image classification using your trained TensorFlow/Keras CNN.

## Project structure

```text
AI-Crop-Disease-Prediction/
├── app.py
├── backend/
│   ├── __init__.py
│   ├── config.py
│   └── predictor.py
├── models/
│   ├── crop_disease_model.keras   # add your trained model here
│   └── class_names.json           # generate from the same training dataset
├── dataset/                       # local only; excluded from Git
├── create_class_names.py
├── train.py
├── evaluate.py
├── confusion_matrix.py
├── requirements.txt
└── runtime.txt
```

## Required before deployment

This ZIP contains the application code, but does NOT contain `crop_disease_model.keras` because that trained model file was not uploaded in this chat. Copy your existing model into `models/`.

Class labels must be in exactly the same order used during model training. With the original Keras `flow_from_directory` setup and default alphabetical ordering, run this locally while the PlantVillage dataset is present:

```bash
python create_class_names.py
```

This creates `models/class_names.json`. Upload that JSON and the trained `.keras` model to GitHub. If training used a custom class order, use the exact saved training order instead.

## Run locally in VS Code

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud

1. Upload the CONTENTS of this project folder to the root of your GitHub repository.
2. Confirm `app.py`, `requirements.txt`, `backend/`, and `models/` are at repository root.
3. Add `models/crop_disease_model.keras` and `models/class_names.json`.
4. Set Main file path to `app.py`.

Do not upload the full PlantVillage dataset to GitHub. The deployed app uses `class_names.json` and the trained model.

## Existing reported results

The original project README reports validation accuracy 81.00% and validation loss 0.6365. These are reported validation results, not a guarantee for every uploaded image.

The app returns an AI classification, not a confirmed agricultural diagnosis.
