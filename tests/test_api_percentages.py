import unittest
from io import BytesIO
from types import SimpleNamespace

import numpy as np
from fastapi import UploadFile
from PIL import Image

import app as ocular_app


class FakeModel:
    def predict(self, batch, verbose):
        return np.array([[0.73, 0.27]])


class PredictionPercentageTests(unittest.TestCase):
    def test_predict_returns_confidence_and_probabilities_as_percentages(self):
        image = BytesIO()
        Image.new("RGB", (4, 4), color="red").save(image, format="PNG")
        image.seek(0)
        state = SimpleNamespace(
            model=FakeModel(),
            class_names=["Disease A", "Disease B"],
            image_size=4,
        )
        request = SimpleNamespace(app=SimpleNamespace(state=state))

        result = ocular_app.predict(
            request,
            UploadFile(filename="retina.png", file=image),
        )

        self.assertEqual(result["confidence"], 73.0)
        self.assertEqual(
            result["probabilities"],
            {"Disease A": 73.0, "Disease B": 27.0},
        )
