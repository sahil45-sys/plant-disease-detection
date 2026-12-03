
import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

# Project paths
MODEL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = MODEL_DIR.parent.parent

MODEL_PATH = MODEL_DIR / "plant_disease_model.h5"
CLASS_PATH = MODEL_DIR / "class_indices.json"
TEST_DIR = PROJECT_DIR / "PlantVillage" / "test"

OUTPUT_DIR = PROJECT_DIR / "evaluation_results"
OUTPUT_DIR.mkdir(exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32


def main():

    print("Loading trained model...")

    model = tf.keras.models.load_model(MODEL_PATH)

    print("Model loaded successfully!")

    # Load saved class mapping
    with open(CLASS_PATH, "r") as f:
        saved_classes = json.load(f)

    saved_classes = {
        int(k): v for k, v in saved_classes.items()
    }

    class_names = [
        saved_classes[i] for i in range(len(saved_classes))
    ]

    # Load test dataset
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    test_gen = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    # Verify class order
    expected_mapping = {
        name: index for index, name in saved_classes.items()
    }

    if test_gen.class_indices != expected_mapping:
        raise ValueError("Test class mapping does not match training!")

    print("\nEvaluating test dataset...")

    loss, accuracy = model.evaluate(test_gen, verbose=1)

    print("\nTEST RESULTS")
    print("-------------------------")
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    # Predictions
    predictions = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_gen.classes

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    )

    print("\nCLASSIFICATION REPORT")
    print(report)

    with open(OUTPUT_DIR / "classification_report.txt", "w") as f:
        f.write(report)

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names)))
    )

    plt.figure(figsize=(20, 18))
    plt.imshow(cm, cmap="Blues")
    plt.title("Plant Disease Detection - Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.xticks(range(len(class_names)), class_names,
               rotation=90, fontsize=6)
    plt.yticks(range(len(class_names)), class_names,
               fontsize=6)
    plt.colorbar()
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=200
    )
    plt.close()

    # Save numerical results
    results = {
        "test_loss": float(loss),
        "test_accuracy": float(accuracy),
        "total_test_images": int(len(y_true)),
        "correct_predictions": int(np.sum(y_true == y_pred)),
        "incorrect_predictions": int(np.sum(y_true != y_pred)),
        "number_of_classes": len(class_names)
    }

    with open(OUTPUT_DIR / "test_results.json", "w") as f:
        json.dump(results, f, indent=4)

    print("\nEvaluation completed successfully!")
    print("Results saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
