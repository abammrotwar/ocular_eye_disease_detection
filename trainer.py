import argparse
import json
import logging
from pathlib import Path

import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png"}
LOGGER = logging.getLogger("eye_disease_trainer")


def project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a folder-based eye disease classifier."
    )
    parser.add_argument("--data-dir", default="data", help="Class-folder dataset")
    parser.add_argument(
        "--base-model",
        default="best_model.keras",
        help="Existing Keras model whose EfficientNetB0 backbone will be reused",
    )
    parser.add_argument(
        "--output-model",
        default="models/eye_disease_classifier.keras",
        help="Path for the trained Keras model",
    )
    parser.add_argument("--epochs", type=positive_int, default=20)
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--image-size", type=positive_int, default=224)
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow training without a GPU (GPU is required by default)",
    )
    return parser.parse_args()


def build_model(
    image_size: int, num_classes: int, source_model_path: Path
) -> tf.keras.Model:
    inputs = tf.keras.Input(
        shape=(image_size, image_size, 3),
        name="fundus_image",
    )

    if source_model_path.is_file():
        LOGGER.info("Loading existing model from %s", source_model_path)
        source_model = tf.keras.models.load_model(
            source_model_path,
            compile=False,
        )
        input_shape = source_model.input_shape
        if (
            isinstance(input_shape, list)
            or len(input_shape) != 4
            or tuple(input_shape[1:]) != (image_size, image_size, 3)
        ):
            raise ValueError(
                f"{source_model_path} must accept "
                f"(None, {image_size}, {image_size}, 3) images; "
                f"found {input_shape!r}"
            )
        try:
            backbone = source_model.get_layer("efficientnetb0")
        except ValueError as exc:
            raise ValueError(
                f"{source_model_path} does not contain an EfficientNetB0 "
                "backbone that this training pipeline can reuse"
            ) from exc
        if not isinstance(backbone, tf.keras.Model):
            raise ValueError("The saved EfficientNetB0 layer is not a model")
    else:
        LOGGER.info(
            "No existing model found at %s; initializing EfficientNetB0 "
            "with ImageNet weights",
            source_model_path,
        )
        backbone = tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights="imagenet",
            input_shape=(image_size, image_size, 3),
        )

    backbone.trainable = False
    features = backbone(inputs, training=False)
    if len(features.shape) == 4:
        features = tf.keras.layers.GlobalAveragePooling2D()(features)
    elif len(features.shape) != 2:
        raise ValueError(
            f"Expected a rank-2 or rank-4 backbone output, got {features.shape}"
        )

    features = tf.keras.layers.BatchNormalization()(features)
    features = tf.keras.layers.Dropout(0.3)(features)
    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float32",
        name="disease_probabilities",
    )(features)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["sparse_categorical_accuracy"],
    )
    return model


def configure_device(allow_cpu: bool) -> None:
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus and not allow_cpu:
        raise RuntimeError(
            "TensorFlow did not detect a GPU. GPU training is required by "
            "default; on Windows, use WSL2 with NVIDIA CUDA support, or pass "
            "--allow-cpu to opt into CPU training."
        )

    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    if gpus:
        LOGGER.info("Training with GPU(s): %s", ", ".join(gpu.name for gpu in gpus))
    else:
        LOGGER.warning("Training on CPU because --allow-cpu was specified")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    configure_device(args.allow_cpu)
    tf.keras.utils.set_random_seed(42)

    data_dir = project_path(args.data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")
    class_directories = [
        path
        for path in data_dir.iterdir()
        if path.is_dir()
        and any(
            image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS
            for image in path.iterdir()
        )
    ]
    if len(class_directories) < 2:
        raise ValueError(
            f"Expected at least two non-empty class folders in {data_dir}"
        )

    train_dataset = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="int",
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
    )
    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="int",
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        shuffle=False,
    )
    class_names = list(train_dataset.class_names)
    if class_names != list(validation_dataset.class_names):
        raise ValueError("Training and validation class order does not match")
    if len(class_names) != len(class_directories):
        raise ValueError("Some class folders were not recognized as image classes")

    autotune = tf.data.AUTOTUNE
    train_dataset = train_dataset.prefetch(autotune)
    validation_dataset = validation_dataset.prefetch(autotune)

    model_path = project_path(args.output_model)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model = build_model(
        image_size=args.image_size,
        num_classes=len(class_names),
        source_model_path=project_path(args.base_model),
    )
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_loss",
            save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=1e-7,
        ),
    ]
    model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=args.epochs,
        callbacks=callbacks,
    )
    model.save(model_path)

    metadata = {
        "class_names": class_names,
        "image_size": args.image_size,
        "input_range": [0, 255],
    }
    metadata_path = model_path.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    LOGGER.info("Saved model to %s", model_path)
    LOGGER.info("Saved class metadata to %s", metadata_path)


if __name__ == "__main__":
    main()
