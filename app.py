import json
import logging
import os
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "eye_disease_classifier.keras"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
LOGGER = logging.getLogger("eye_disease_api")


def configured_model_path() -> Path:
    configured = Path(
        os.environ.get("EYE_MODEL_PATH", str(DEFAULT_MODEL_PATH))
    ).expanduser()
    return configured if configured.is_absolute() else PROJECT_ROOT / configured


def load_classifier(model_path: Path) -> tuple[tf.keras.Model, list[str], int]:
    metadata_path = model_path.with_suffix(".json")
    with metadata_path.open(encoding="utf-8") as metadata_file:
        metadata: Any = json.load(metadata_file)

    if not isinstance(metadata, dict):
        raise ValueError(f"Model metadata must be a JSON object: {metadata_path}")
    class_names = metadata.get("class_names")
    image_size = metadata.get("image_size")
    if (
        not isinstance(class_names, list)
        or not class_names
        or not all(isinstance(name, str) and name for name in class_names)
    ):
        raise ValueError(f"Invalid class_names in {metadata_path}")
    if not isinstance(image_size, int) or image_size <= 0:
        raise ValueError(f"Invalid image_size in {metadata_path}")

    model = tf.keras.models.load_model(model_path, compile=False)
    input_shape = model.input_shape
    output_shape = model.output_shape
    if (
        isinstance(input_shape, list)
        or len(input_shape) != 4
        or tuple(input_shape[1:]) != (image_size, image_size, 3)
    ):
        raise ValueError(
            f"Model input shape {input_shape!r} does not match metadata "
            f"image_size={image_size}"
        )
    if (
        isinstance(output_shape, list)
        or len(output_shape) != 2
        or output_shape[-1] != len(class_names)
    ):
        raise ValueError(
            f"Model output shape {output_shape!r} does not match "
            f"{len(class_names)} class names"
        )
    return model, class_names, image_size


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = configured_model_path()
    app.state.model = None
    app.state.class_names = []
    app.state.image_size = None
    if not model_path.is_file():
        LOGGER.warning("Model file not found: %s", model_path)
    else:
        try:
            model, class_names, image_size = load_classifier(model_path)
        except FileNotFoundError:
            LOGGER.exception(
                "Model metadata is missing; train the classifier with trainer.py"
            )
            raise
        app.state.model = model
        app.state.class_names = class_names
        app.state.image_size = image_size
        LOGGER.info("Loaded model from %s", model_path)
    yield


app = FastAPI(
    title="Eye Disease Classifier",
    description=(
        "Classifies fundus images into the dataset's disease categories. "
        "Confidence and class probabilities are percentages from 0 to 100. "
        "Predictions are for research and must not be used as a medical diagnosis."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    ready = request.app.state.model is not None
    return {
        "status": "ready" if ready else "model_not_loaded",
        "model_loaded": ready,
        "classes": request.app.state.class_names,
    }


@app.post("/predict")
def predict(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
    model = request.app.state.model
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Classifier model is not loaded. Train it with trainer.py first.",
        )

    contents = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MB limit")

    try:
        with Image.open(BytesIO(contents)) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions exceed the supported limit",
                )
            image.load()
            image = image.convert("RGB").resize(
                (request.app.state.image_size, request.app.state.image_size)
            )
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image") from exc

    batch = np.expand_dims(np.asarray(image, dtype=np.float32), axis=0)
    probabilities = np.asarray(model.predict(batch, verbose=0))[0]
    if probabilities.shape != (len(request.app.state.class_names),):
        LOGGER.error("Model returned unexpected prediction shape %s", probabilities.shape)
        raise HTTPException(status_code=500, detail="Classifier returned invalid output")

    class_names = request.app.state.class_names
    best_index = int(np.argmax(probabilities))
    return {
        "prediction": class_names[best_index],
        "confidence": float(probabilities[best_index]) * 100.0,
        "probabilities": {
            name: float(probabilities[index]) * 100.0
            for index, name in enumerate(class_names)
        },
        "disclaimer": "This result is not a medical diagnosis.",
    }
