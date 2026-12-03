"""
Plant Disease Prediction - model training script
Author: Yogesh Saini (Reg. No. 12529474)

Trains a CNN (MobileNetV2 transfer learning) on the PlantVillage dataset.

Usage:
    python train.py --data_dir path/to/PlantVillage/color --epochs 5 --fine_tune_epochs 5

The data_dir must contain one sub-folder per class, for example:
    color/Tomato___Late_blight/img1.jpg
    color/Apple___healthy/img2.jpg
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

IMG_SIZE = (224, 224)
MODEL_DIR = "model"


def load_datasets(data_dir, batch_size):
    """Split data into train (80%), validation (10%) and test (10%)."""
    train_ds = keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=batch_size,
    )
    holdout_ds = keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=False,
    )
    class_names = train_ds.class_names
    n_batches = tf.data.experimental.cardinality(holdout_ds).numpy()
    half = n_batches // 2
    val_ds = holdout_ds.take(half)
    test_ds = holdout_ds.skip(half)

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)
    test_ds = test_ds.prefetch(autotune)
    return train_ds, val_ds, test_ds, class_names


def build_model(num_classes):
    """MobileNetV2 (ImageNet weights) + small classification head.

    Pre-processing (scaling to [-1, 1]) and augmentation are part of the model,
    so the web app can feed raw 0-255 RGB images of size 224x224.
    """
    base = keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet"
    )
    base.trainable = False

    inputs = keras.Input(shape=IMG_SIZE + (3,))
    x = layers.RandomFlip("horizontal_and_vertical")(inputs)
    x = layers.RandomRotation(0.15)(x)
    x = layers.RandomZoom(0.15)(x)
    x = layers.Rescaling(1.0 / 127.5, offset=-1)(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs), base


def plot_history(histories, path):
    acc, val_acc, loss, val_loss = [], [], [], []
    for h in histories:
        acc += h.history["accuracy"]
        val_acc += h.history["val_accuracy"]
        loss += h.history["loss"]
        val_loss += h.history["val_loss"]

    plt.figure(figsize=(11, 4))
    plt.subplot(1, 2, 1)
    plt.plot(acc, label="train")
    plt.plot(val_acc, label="validation")
    plt.title("Accuracy")
    plt.xlabel("epoch")
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(loss, label="train")
    plt.plot(val_loss, label="validation")
    plt.title("Loss")
    plt.xlabel("epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def evaluate(model, test_ds, class_names):
    y_true, y_pred = [], []
    for images, labels in test_ds:
        probs = model.predict(images, verbose=0)
        y_true += labels.numpy().tolist()
        y_pred += np.argmax(probs, axis=1).tolist()

    report = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))),
        target_names=class_names, zero_division=0,
    )
    print(report)
    with open(os.path.join(MODEL_DIR, "metrics.txt"), "w") as f:
        f.write(report)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    plt.figure(figsize=(14, 12))
    plt.imshow(cm, cmap="Greens")
    plt.title("Confusion matrix (test set)")
    plt.xlabel("Predicted class index")
    plt.ylabel("True class index")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Folder with one sub-folder per class")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--fine_tune_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    os.makedirs(MODEL_DIR, exist_ok=True)
    train_ds, val_ds, test_ds, class_names = load_datasets(args.data_dir, args.batch_size)
    print(f"Found {len(class_names)} classes")

    with open(os.path.join(MODEL_DIR, "class_names.json"), "w") as f:
        json.dump(class_names, f, indent=2)

    model, base = build_model(len(class_names))
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    print("Stage 1: training the classification head")
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs)
    histories = [h1]

    if args.fine_tune_epochs > 0:
        print("Stage 2: fine-tuning the top layers of MobileNetV2")
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        model.compile(
            optimizer=keras.optimizers.Adam(1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.fine_tune_epochs)
        histories.append(h2)

    plot_history(histories, os.path.join(MODEL_DIR, "training_curves.png"))

    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")
    evaluate(model, test_ds, class_names)

    model.save(os.path.join(MODEL_DIR, "plant_model.keras"))
    print(f"Saved model to {MODEL_DIR}/plant_model.keras")


if __name__ == "__main__":
    main()
