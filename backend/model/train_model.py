
import argparse
import json
import os

import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32


def build_model(num_classes):

    base = MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights="imagenet"
    )

    base.trainable = False

    model = models.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", default="PlantVillage")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument(
        "--out",
        default="backend/model/plant_disease_model.h5"
    )

    args = parser.parse_args()

    train_dir = os.path.join(args.data_dir, "train")
    val_dir = os.path.join(args.data_dir, "val")
    test_dir = os.path.join(args.data_dir, "test")

    for folder in [train_dir, val_dir, test_dir]:
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Missing folder: {folder}")

    output_dir = os.path.dirname(args.out)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        zoom_range=0.15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True
    ).flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical"
    )

    classes = list(train_gen.class_indices.keys())

    valid_gen = ImageDataGenerator(
        rescale=1.0 / 255
    ).flow_from_directory(
        val_dir,
        classes=classes,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    test_gen = ImageDataGenerator(
        rescale=1.0 / 255
    ).flow_from_directory(
        test_dir,
        classes=classes,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    if train_gen.num_classes != valid_gen.num_classes:
        raise ValueError("Training and validation classes do not match.")

    if train_gen.num_classes != test_gen.num_classes:
        raise ValueError("Training and testing classes do not match.")

    model = build_model(train_gen.num_classes)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            patience=3,
            restore_best_weights=True
        ),

        tf.keras.callbacks.ModelCheckpoint(
            args.out,
            save_best_only=True,
            monitor="val_loss"
        )
    ]

    print("\n========== MODEL TRAINING ==========\n")

    model.fit(
        train_gen,
        validation_data=valid_gen,
        epochs=args.epochs,
        callbacks=callbacks
    )

    # Save class mapping
    class_indices = {
        v: k for k, v in train_gen.class_indices.items()
    }

    mapping_path = os.path.join(
        output_dir, "class_indices.json"
    )

    with open(mapping_path, "w") as f:
        json.dump(class_indices, f, indent=2)

    # Load best saved model
    model = tf.keras.models.load_model(args.out)

    print("\n========== MODEL TESTING ==========\n")

    loss, accuracy = model.evaluate(test_gen)

    predictions = model.predict(test_gen)

    y_pred = np.argmax(predictions, axis=1)
    y_true = test_gen.classes

    print("\nTest Accuracy:", round(accuracy * 100, 2), "%")
    print("Test Loss:", round(loss, 4))

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0
    )

    print("\n========== CLASSIFICATION REPORT ==========\n")
    print(report)

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(classes)))
    )

    np.savetxt(
        os.path.join(output_dir, "confusion_matrix.csv"),
        cm,
        delimiter=",",
        fmt="%d"
    )

    with open(
        os.path.join(output_dir, "classification_report.txt"),
        "w"
    ) as f:
        f.write(report)

    print("\n========== COMPLETED ==========")
    print("Model saved:", args.out)
    print("Class mapping saved:", mapping_path)
    print("Confusion matrix saved.")
    print("Classification report saved.")


if __name__ == "__main__":
    main()
