# Plant Disease Prediction

Detects plant diseases from a photo of a leaf using Deep Learning (CNN).

**Author:** Yogesh Saini  |  **Registration No:** 12529474

## What it does
The user uploads a leaf photo in a web page. The app resizes the image to 224x224,
passes it to a trained CNN (MobileNetV2 transfer learning) and shows the crop,
disease name, confidence score, top 3 predictions and a basic treatment suggestion.

## Tech stack
- Python, TensorFlow / Keras (MobileNetV2, transfer learning)
- NumPy, Pillow, Matplotlib, scikit-learn
- Flask (backend), HTML + CSS + JavaScript (frontend)
- PlantVillage dataset (38 classes, 14 crops), Google Colab for training

## Project structure
```
plant-disease-prediction/
  train.py            # trains and evaluates the model
  app.py              # Flask web app
  advice.py           # treatment advice for each disease
  requirements.txt
  templates/index.html
  static/style.css
  static/script.js
  model/              # created by train.py (model, class names, metrics, graphs)
```

## How to run

### 1. Install
```
python -m venv venv
venv\Scripts\activate        # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

### 2. Get the dataset
Download the **PlantVillage** dataset from Kaggle (search "PlantVillage dataset")
and unzip it. Use the folder that contains one sub-folder per class
(for example the `color` folder), like `Tomato___Late_blight/`, `Apple___healthy/`.

### 3. Train the model
```
python train.py --data_dir path/to/PlantVillage/color --epochs 5 --fine_tune_epochs 5
```
Training is slow on a normal laptop CPU. For a GPU, use **Google Colab**:
upload the project and the dataset (or mount Google Drive), choose
Runtime > Change runtime type > GPU, and run the same command with `!python train.py ...`.
Then download the generated `model/` folder into this project.

Outputs in `model/`:
- `plant_model.keras` - trained model
- `class_names.json` - list of classes
- `metrics.txt` - precision, recall, F1-score per class
- `confusion_matrix.png` and `training_curves.png` - graphs for your report
- The test accuracy is printed in the terminal at the end of training.

### 4. Run the web app
```
python app.py
```
Open http://127.0.0.1:5000 and upload a leaf image.

## Notes
- Use a clear, close-up photo of a single leaf for best results. PlantVillage images
  are taken on plain backgrounds, so photos with busy backgrounds may be less accurate.
- The suggestions are general guidance only. Consult an agriculture expert before
  using any pesticide.

## Future scope
Android app with TFLite, local language support, weather and soil data, more crops
and real field images.
