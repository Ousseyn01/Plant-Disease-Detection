"""Chargement du modèle CNN et prédiction sur une image de feuille de pomme de terre.

Module partagé par l'interface Streamlit (app/) et l'API FastAPI (api/).
"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "model_v2.keras"
IMAGE_SIZE = 256

# Ordre identique à celui de image_dataset_from_directory (ordre alphabétique des dossiers)
CLASS_NAMES = ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"]

CLASS_INFO = {
    "Potato___Early_blight": {
        "label": "Alternariose (Early blight)",
        "healthy": False,
        "description": (
            "Maladie fongique causée par *Alternaria solani*. Elle forme des taches brunes "
            "aux cercles concentriques, souvent entourées d'un halo jaune, d'abord sur les "
            "feuilles les plus âgées."
        ),
        "advice": (
            "Retirer les feuilles touchées, éviter d'arroser le feuillage et pratiquer "
            "la rotation des cultures."
        ),
    },
    "Potato___Late_blight": {
        "label": "Mildiou (Late blight)",
        "healthy": False,
        "description": (
            "Maladie causée par *Phytophthora infestans*. Elle forme des taches brun foncé "
            "d'aspect huileux qui s'étendent vite par temps humide. C'est la maladie la "
            "plus destructrice de la pomme de terre."
        ),
        "advice": (
            "Agir vite : isoler ou détruire les plants touchés et surveiller les plants "
            "voisins, car la propagation est rapide."
        ),
    },
    "Potato___healthy": {
        "label": "Feuille saine",
        "healthy": True,
        "description": "Aucun symptôme de maladie détecté sur cette feuille.",
        "advice": "Continuer la surveillance régulière de la culture.",
    },
}


def load_model(path: Path | str = MODEL_PATH):
    """Charge le modèle Keras (import de TensorFlow seulement à l'appel)."""
    import tensorflow as tf

    return tf.keras.models.load_model(str(path))


def preprocess(image: Image.Image) -> np.ndarray:
    """Convertit une image PIL en batch (1, 256, 256, 3) de pixels 0-255.

    Le modèle contient déjà ses couches Resizing et Rescaling(1/255) :
    on ne normalise donc pas ici.
    """
    image = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(array, axis=0)


def read_image(data: bytes) -> Image.Image:
    return Image.open(BytesIO(data))


def predict(model, image: Image.Image) -> dict:
    """Renvoie la classe prédite, la confiance et les probabilités de chaque classe."""
    probs = model.predict(preprocess(image), verbose=0)[0]
    idx = int(np.argmax(probs))
    predicted = CLASS_NAMES[idx]
    return {
        "class": predicted,
        "label": CLASS_INFO[predicted]["label"],
        "confidence": float(probs[idx]),
        "probabilities": {name: float(p) for name, p in zip(CLASS_NAMES, probs)},
    }
