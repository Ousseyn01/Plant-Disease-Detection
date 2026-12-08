"""Interface Streamlit : détection des maladies de la pomme de terre.

Lancement (depuis la racine du projet) :
    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.predictor import CLASS_INFO, CLASS_NAMES, MODEL_PATH, load_model, predict  # noqa: E402

SAMPLES_DIR = ROOT_DIR / "samples"
CONFIDENCE_THRESHOLD = 0.70

st.set_page_config(page_title="Potato Disease Detection", page_icon="🥔", layout="wide")

st.markdown(
    """
    <style>
    .result-card {padding: 1.2rem 1.4rem; border-radius: 12px; margin-bottom: 1rem;}
    .result-healthy {background: #e8f5e9; border-left: 6px solid #2e7d32;}
    .result-disease {background: #fff3e0; border-left: 6px solid #e65100;}
    .result-card h2 {margin: 0 0 .3rem 0; color: #1b1b1b;}
    .result-card p {margin: 0; color: #333;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Chargement du modèle…")
def get_model():
    return load_model(MODEL_PATH)


# ---------- Barre latérale ----------
with st.sidebar:
    st.header("🥔 À propos")
    st.write(
        "Ce modèle CNN (TensorFlow/Keras) classe une photo de feuille de pomme de terre "
        "dans l'une des 3 catégories du dataset **PlantVillage**."
    )
    for name in CLASS_NAMES:
        st.markdown(f"- **{CLASS_INFO[name]['label']}**")
    st.divider()
    st.caption(f"Modèle : `{MODEL_PATH.name}` · entrée 256×256 px")
    st.caption(
        f"Si la confiance est inférieure à {CONFIDENCE_THRESHOLD:.0%}, "
        "le résultat est signalé comme incertain."
    )

# ---------- En-tête ----------
st.title("🥔 Détection des maladies de la pomme de terre")
st.write("Chargez la photo d'une feuille : le modèle indique la maladie détectée et son niveau de confiance.")

# ---------- Choix de l'image ----------
tab_upload, tab_sample = st.tabs(["📤 Charger une image", "🖼️ Essayer un exemple"])
image = None

with tab_upload:
    uploaded = st.file_uploader("Image de feuille (JPG ou PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        image = Image.open(uploaded)

with tab_sample:
    samples = sorted(SAMPLES_DIR.glob("*.jpg"))
    if samples:
        choice = st.selectbox("Image d'exemple", ["—"] + [p.name for p in samples])
        if choice != "—" and image is None:
            image = Image.open(SAMPLES_DIR / choice)
    else:
        st.info("Aucune image dans le dossier samples/.")

# ---------- Prédiction ----------
if image is None:
    st.info("👆 Chargez une image ou choisissez un exemple pour lancer l'analyse.")
    st.stop()

model = get_model()
with st.spinner("Analyse en cours…"):
    result = predict(model, image)

info = CLASS_INFO[result["class"]]
confidence = result["confidence"]

col_img, col_res = st.columns([1, 1.3], gap="large")

with col_img:
    st.image(image, caption="Image analysée", use_container_width=True)

with col_res:
    css = "result-healthy" if info["healthy"] else "result-disease"
    icon = "✅" if info["healthy"] else "⚠️"
    st.markdown(
        f"""<div class="result-card {css}">
              <p>Diagnostic</p>
              <h2>{icon} {info['label']}</h2>
            </div>""",
        unsafe_allow_html=True,
    )

    st.metric("Niveau de confiance", f"{confidence:.1%}")
    st.progress(confidence)
    if confidence < CONFIDENCE_THRESHOLD:
        st.warning(
            "Confiance faible : le modèle hésite. Essayez une photo plus nette, "
            "centrée sur une seule feuille."
        )

    st.subheader("Probabilités par classe")
    for name in sorted(CLASS_NAMES, key=lambda n: -result["probabilities"][n]):
        p = result["probabilities"][name]
        st.write(f"{CLASS_INFO[name]['label']} : **{p:.1%}**")
        st.progress(p)

    with st.expander("ℹ️ En savoir plus sur ce diagnostic", expanded=True):
        st.markdown(info["description"])
        st.markdown(f"**Conseil :** {info['advice']}")

st.caption(
    "⚠️ Outil pédagogique : ce diagnostic automatique ne remplace pas l'avis d'un expert agronome."
)
