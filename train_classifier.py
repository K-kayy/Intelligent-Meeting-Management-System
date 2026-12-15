import json
from pathlib import Path
import cv2
import numpy as np
import tf_keras as keras
from deepface import DeepFace

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
WEIGHTS_PATH = BASE_DIR / "face_classifier.weights.h5"
MODEL_PATH = BASE_DIR / "face_classifier.keras"
LABELS_JSON_PATH = BASE_DIR / "class_names.json"
TRAINING_METRICS_PATH = BASE_DIR / "training_metrics.json"
TRAIN_DIR = DATASET_DIR / "Train"
VALIDATION_DIR = DATASET_DIR / "Validation"

MODEL_NAME = "Facenet512"
DETECTOR_BACKEND = "yunet"
SEED = 42
VALIDATION_FRACTION = 0.20
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}


def load_image_bgr(img_path: Path):
    if img_path.suffix.lower() in {".heic", ".heif"}:
        try:
            from pillow_heif import open_heif
        except ImportError as e:
            raise RuntimeError(
                "HEIC images require pillow-heif. Install it with: "
                "python -m pip install pillow-heif"
            ) from e

        image = open_heif(str(img_path)).to_pillow().convert("RGB")
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)

    data = np.fromfile(str(img_path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def extract_embeddings(
    split_dir: Path, class_names: list[str], label_to_idx: dict[str, int]
):
    X_list = []
    y_list = []

    for person_name in class_names:
        person_dir = split_dir / person_name
        for img_path in sorted(person_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            img = load_image_bgr(img_path)
            if img is None:
                print(f"Skipped (unreadable/empty file): {img_path}")
                continue

            try:
                objs = DeepFace.represent(
                    img_path=img,
                    model_name=MODEL_NAME,
                    detector_backend=DETECTOR_BACKEND,
                    align=True,
                    enforce_detection=True,
                )
                emb = np.array(objs[0]["embedding"], dtype=np.float32)
                X_list.append(emb)
                y_list.append(label_to_idx[person_name])
            except Exception as e:
                print(f"Skipped ({e}): {img_path}")

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int32)


def build_classifier(input_dim: int, num_classes: int) -> keras.Model:
    return keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(num_classes, activation="softmax"),
    ])


def main():
    keras.utils.set_random_seed(SEED)

    if not DATASET_DIR.exists() or not DATASET_DIR.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_DIR}")

    has_predefined_split = TRAIN_DIR.is_dir() and VALIDATION_DIR.is_dir()
    class_dir = TRAIN_DIR if has_predefined_split else DATASET_DIR
    class_names = sorted([d.name for d in class_dir.iterdir() if d.is_dir()])
    if len(class_names) < 2:
        raise ValueError(
            f"Found {len(class_names)} person folder(s) in '{class_dir}'. "
            "Need at least 2 person subfolders to train a Keras classifier."
        )

    label_to_idx = {name: idx for idx, name in enumerate(class_names)}
    if has_predefined_split:
        validation_classes = {
            d.name for d in VALIDATION_DIR.iterdir() if d.is_dir()
        }
        if validation_classes != set(class_names):
            raise ValueError(
                "Train and Validation folders must contain the same person subfolders."
            )
        X_train, y_train = extract_embeddings(TRAIN_DIR, class_names, label_to_idx)
        X_validation, y_validation = extract_embeddings(
            VALIDATION_DIR, class_names, label_to_idx
        )
    else:
        X, y = extract_embeddings(DATASET_DIR, class_names, label_to_idx)
        if len(X) < 2:
            raise RuntimeError("Not enough valid face images extracted to train the model.")

        # Stratified split: keep each person in both the training and validation sets.
        rng = np.random.default_rng(SEED)
        train_indices = []
        validation_indices = []
        for class_idx in range(len(class_names)):
            class_indices = np.flatnonzero(y == class_idx)
            rng.shuffle(class_indices)
            validation_count = max(1, int(round(len(class_indices) * VALIDATION_FRACTION)))
            validation_count = min(validation_count, len(class_indices) - 1)
            validation_indices.extend(class_indices[:validation_count])
            train_indices.extend(class_indices[validation_count:])

        X_train, y_train = X[train_indices], y[train_indices]
        X_validation, y_validation = X[validation_indices], y[validation_indices]

    if len(X_train) == 0 or len(X_validation) == 0:
        raise RuntimeError(
            "Not enough valid face images extracted from the training and validation sets."
        )

    for split_name, labels in (("training", y_train), ("validation", y_validation)):
        missing_classes = [
            class_names[class_idx]
            for class_idx in range(len(class_names))
            if not np.any(labels == class_idx)
        ]
        if missing_classes:
            raise RuntimeError(
                f"No valid face images found for these classes in the {split_name} set: "
                + ", ".join(missing_classes)
            )

    X_train = X_train / np.maximum(
        np.linalg.norm(X_train, axis=1, keepdims=True), 1e-8
    )
    X_validation = X_validation / np.maximum(
        np.linalg.norm(X_validation, axis=1, keepdims=True), 1e-8
    )

    train_counts = np.bincount(y_train, minlength=len(class_names)).astype(np.float32)
    class_weights = {
        class_idx: float(len(y_train) / (len(class_names) * count))
        for class_idx, count in enumerate(train_counts)
        if count > 0
    }

    model = build_classifier(input_dim=X_train.shape[1], num_classes=len(class_names))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
    ]

    model.fit(
        X_train,
        y_train,
        epochs=30,
        batch_size=min(16, len(X_train)),
        shuffle=True,
        validation_data=(X_validation, y_validation),
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    train_loss, train_accuracy = model.evaluate(
        X_train, y_train, verbose=0, return_dict=False
    )
    validation_loss, validation_accuracy = model.evaluate(
        X_validation, y_validation, verbose=0, return_dict=False
    )
    model.save_weights(str(WEIGHTS_PATH))
    model.save(str(MODEL_PATH))
    LABELS_JSON_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    TRAINING_METRICS_PATH.write_text(
        json.dumps(
            {
                "seed": SEED,
                "embedding_model": MODEL_NAME,
                "detector_backend": DETECTOR_BACKEND,
                "train_samples": int(len(X_train)),
                "validation_samples": int(len(X_validation)),
                "train_accuracy": float(train_accuracy),
                "train_loss": float(train_loss),
                "validation_accuracy": float(validation_accuracy),
                "validation_loss": float(validation_loss),
                "train_class_counts": {
                    name: int(count)
                    for name, count in zip(
                        class_names, np.bincount(y_train, minlength=len(class_names))
                    )
                },
                "validation_class_counts": {
                    name: int(count)
                    for name, count in zip(
                        class_names,
                        np.bincount(y_validation, minlength=len(class_names)),
                    )
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved model to {MODEL_PATH.resolve()}")
    print(f"Saved weights to {WEIGHTS_PATH.resolve()} and labels to {LABELS_JSON_PATH.resolve()}")
    print(
        f"Training accuracy: {train_accuracy:.4f}; "
        f"validation accuracy: {validation_accuracy:.4f}"
    )


if __name__ == "__main__":
    main()