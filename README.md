# 🥔 Potato Disease Detection — Classification CNN

Détection automatique des maladies de la pomme de terre à partir d'une photo de feuille,
avec un réseau de neurones convolutif (CNN) entraîné sur le dataset **PlantVillage**.

Le projet comprend une **interface Streamlit** : on charge une image, et l'application
affiche la maladie détectée, le **niveau de confiance** du modèle et la probabilité de
chaque classe. Une **API FastAPI** permet aussi d'utiliser le modèle depuis une autre application.

![Démo de l'application Streamlit](assets/demo.png)

---

## 🎯 Classes détectées

| Classe | Description |
|---|---|
| **Alternariose** (Early blight) | Maladie fongique (*Alternaria solani*) : taches brunes aux cercles concentriques |
| **Mildiou** (Late blight) | *Phytophthora infestans* : taches brun foncé d'aspect huileux, propagation rapide |
| **Feuille saine** (Healthy) | Aucun symptôme |

---

## 📁 Structure du projet

```
potato-disease-detection/
├── app/
│   └── streamlit_app.py     # Interface graphique Streamlit
├── api/
│   └── main.py              # API REST FastAPI (/ping, /predict)
├── src/
│   └── predictor.py         # Chargement du modèle + prétraitement + prédiction
├── models/
│   ├── model_v1.keras       # Premier modèle entraîné
│   └── model_v2.keras       # Modèle utilisé par l'application
├── notebooks/
│   └── plantvillage.ipynb   # Exploration, entraînement et évaluation du CNN
├── samples/                 # Images d'exemple pour tester l'application
├── data/
│   └── README.md            # Instructions pour récupérer le dataset
├── assets/
│   └── demo.png             # Capture d'écran pour le README
├── requirements.txt
└── .gitignore
```

---

## 🚀 Installation

```bash
git clone https://github.com/<votre-utilisateur>/potato-disease-detection.git
cd potato-disease-detection

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

---

## 🖥️ Lancer l'interface Streamlit

```bash
streamlit run app/streamlit_app.py
```

L'application s'ouvre sur http://localhost:8501.
Chargez une photo de feuille (JPG/PNG) ou choisissez une image dans l'onglet **Essayer un exemple**.

L'application affiche :
- le **diagnostic** (maladie détectée) ;
- le **niveau de confiance** (ex. : 93,4 %) ;
- les **probabilités** des 3 classes ;
- une courte **description** de la maladie et un conseil.

Si la confiance est inférieure à 70 %, un avertissement indique que le modèle hésite.

---

## 🔌 Lancer l'API FastAPI

```bash
uvicorn api.main:app --reload --port 8000
```

Documentation interactive : http://localhost:8000/docs

Exemple d'appel :

```bash
curl -X POST -F "file=@samples/early_blight_1.jpg" http://localhost:8000/predict
```

Réponse :

```json
{
  "class": "Potato___Early_blight",
  "label": "Alternariose (Early blight)",
  "confidence": 0.998,
  "probabilities": {
    "Potato___Early_blight": 0.998,
    "Potato___Late_blight": 0.002,
    "Potato___healthy": 0.000
  }
}
```

---

## 🧠 Le modèle

- **Données** : 2 152 images (1 000 Early blight, 1 000 Late blight, 152 Healthy), 256×256 px.
- **Découpage** : 80 % entraînement / 10 % validation / 10 % test.
- **Prétraitement intégré au modèle** : redimensionnement + normalisation (1/255).
- **Augmentation de données** : retournements horizontaux/verticaux et rotations aléatoires.
- **Architecture** : 6 blocs `Conv2D + MaxPooling2D` (32 puis 64 filtres) → `Flatten` → `Dense(64)` → `Dense(3, softmax)`.
- **Entraînement** : optimiseur Adam, perte `SparseCategoricalCrossentropy`, 10 époques, batch de 32.

### Réentraîner le modèle

1. Téléchargez le dataset (voir [`data/README.md`](data/README.md)) dans `data/PlantVillage/`.
2. Ouvrez `notebooks/plantvillage.ipynb` et exécutez toutes les cellules.
3. Le modèle est sauvegardé automatiquement dans `models/` avec un nouveau numéro de version.

---

## 🛠️ Technologies

Python · TensorFlow / Keras · NumPy · Pillow · Matplotlib · Streamlit · FastAPI · Uvicorn

---

## ⚠️ Limites

- Le dataset contient des photos prises en laboratoire, sur fond uni. Les performances peuvent baisser sur des photos prises au champ.
- La classe *Healthy* contient peu d'images (152), ce qui peut déséquilibrer l'apprentissage.
- Cet outil a un but pédagogique et ne remplace pas l'avis d'un expert agronome.

---

## 👤 Auteur

**Ousseynou Ndiaye** — Étudiant en Master 1 Mathématiques appliquées - parcours Big Data, Université de Pau et des Pays de l'Adour
