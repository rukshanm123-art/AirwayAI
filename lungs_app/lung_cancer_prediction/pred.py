import os
import uuid
import logging

import cv2
import numpy as np
import tensorflow as tf
import efficientnet.tfkeras  # noqa: F401 – registers EfficientNet layers
from django.conf import settings

logger = logging.getLogger('lungs_app')

_MODEL_PATH = os.path.join(
    settings.BASE_DIR, 'lungs_app', 'lung_cancer_prediction', 'best.h5'
)
_CLASSES = ['Benign', 'Malignant', 'Normal']
_NUM_CLASSES = len(_CLASSES)

_model = None


def _get_model():
    global _model
    if _model is None:
        if not os.path.isfile(_MODEL_PATH):
            raise FileNotFoundError(
                f'Model file not found: {_MODEL_PATH}. '
                'Place best.h5 in the model/ directory.'
            )
        _model = tf.keras.models.load_model(_MODEL_PATH, compile=False)
        logger.info('EfficientNet model loaded from %s', _MODEL_PATH)
    return _model


def _preprocess(image_path: str) -> np.ndarray:
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f'Could not read image: {image_path}')
    img = cv2.resize(img, (224, 224))
    return np.expand_dims(img, 0).astype(np.float32) / 255.0


def _compute_confidence(preds: np.ndarray) -> float:
    if _NUM_CLASSES == 2:
        return float(1 - preds) if preds < 0.5 else float(preds)
    return float(np.amax(preds))


def _threshold(preds: np.ndarray) -> int:
    if _NUM_CLASSES == 2:
        p = preds.copy()
        p[p < 0.5] = 0
        p[p != 0] = 1
        return int(p)
    return int(np.argmax(preds))


def _annotate_and_save(image_path: str, label: str, confidence: float) -> str:
    """Draw label + confidence on the image and save to media/trained/."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f'Could not read image for annotation: {image_path}')

    cv2.putText(img, label, (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, f'conf={confidence:.2f}', (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    trained_dir = os.path.join(settings.MEDIA_ROOT, 'trained')
    os.makedirs(trained_dir, exist_ok=True)

    filename = uuid.uuid4().hex + '.jpg'
    output_path = os.path.join(trained_dir, filename)
    if not cv2.imwrite(output_path, img):
        raise IOError(f'Failed to write annotated image: {output_path}')

    logger.info('Annotated image saved: %s', output_path)
    return os.path.join('trained', filename)


def startloadmodel(uploaded_img: str):
    """
    Run inference on a single CT-scan image.

    Returns:
        (confidence: float, output_relative_path: str, class_name: str)
    """
    model = _get_model()
    img_tensor = _preprocess(uploaded_img)
    raw_preds = np.squeeze(model.predict(img_tensor)[0])
    confidence = _compute_confidence(raw_preds)
    label_idx = _threshold(raw_preds)
    class_name = _CLASSES[label_idx]
    logger.info('Prediction: class=%s confidence=%.4f', class_name, confidence)
    output_path = _annotate_and_save(uploaded_img, class_name, confidence)
    return round(float(confidence) * 100, 2), output_path, class_name
