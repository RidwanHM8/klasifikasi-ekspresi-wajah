
import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
import json, os

st.set_page_config(
    page_title = "Klasifikasi Ekspresi Wajah",
    page_icon  = "🎭",
    layout     = "wide",
    initial_sidebar_state = "expanded"
)

st.markdown("""
<style>
  .main-header {
    text-align: center;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white; padding: 2rem; border-radius: 15px; margin-bottom: 2rem;
  }
  .result-box {
    background: #f8f9fa; border: 2px solid #dee2e6;
    border-radius: 12px; padding: 1.5rem; margin: 0.8rem 0;
  }
  .pred-class { font-size: 2rem; font-weight: bold; color: #764ba2; text-align: center; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
  <h1>🎭 Klasifikasi Ekspresi Wajah</h1>
  <p>CNN From Scratch vs Transfer Learning (MobileNetV2)</p>
  <p style="font-size:0.85rem;opacity:0.85;">
    Proyek Akhir AI for Education — PTIK FKIP UNS<br>
    Bagus Satyo Nugroho (K3523022) &amp; Ridwan Hakim Mashadi (K3523066)
  </p>
</div>
""", unsafe_allow_html=True)

EMOJI_MAP = {"senang": "😊", "marah": "😠", "sedih": "😢"}
IMAGE_SIZE = (224, 224)

@st.cache_resource
def load_models():
    cnn = tf.keras.models.load_model("cnn_model.h5")
    tl  = tf.keras.models.load_model("tl_model.h5")
    with open("label_info.json") as f:
        info = json.load(f)
    return cnn, tl, info["class_names"]

try:
    cnn_model, tl_model, CLASS_NAMES = load_models()
    models_loaded = True
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    models_loaded = False

with st.sidebar:
    st.header("⚙️ Pengaturan")
    model_choice = st.radio(
        "Pilih Model:",
        ["Transfer Learning (MobileNetV2) ⭐", "CNN From Scratch"]
    )
    st.markdown("---")
    st.markdown("**Kelas yang Dapat Dideteksi:**")
    for cls in (CLASS_NAMES if models_loaded else ["senang","marah","sedih"]):
        e = EMOJI_MAP.get(cls, "")
        st.write(f"{e} {cls.capitalize()}")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📤 Upload Gambar Wajah")
    uploaded = st.file_uploader(
        "Pilih file gambar (JPG/PNG)", type=["jpg","jpeg","png"]
    )
    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, caption="Gambar yang diupload", use_column_width=True)

with col2:
    st.subheader("🔍 Hasil Prediksi")
    if uploaded and models_loaded:
        img_resized = img.resize(IMAGE_SIZE)
        img_arr = np.array(img_resized) / 255.0
        img_batch = np.expand_dims(img_arr, axis=0)

        model = tl_model if "Transfer" in model_choice else cnn_model
        preds = model.predict(img_batch, verbose=0)[0]
        pred_idx = int(np.argmax(preds))
        pred_cls = CLASS_NAMES[pred_idx]
        confidence = float(preds[pred_idx])

        emoji = EMOJI_MAP.get(pred_cls, "")
        st.markdown(f'<div class="result-box"><p class="pred-class">{emoji} {pred_cls.upper()}</p></div>', unsafe_allow_html=True)
        st.metric("Confidence", f"{confidence*100:.2f}%")
        st.markdown("**Probabilitas Semua Kelas:**")
        for i, cls in enumerate(CLASS_NAMES):
            e = EMOJI_MAP.get(cls, "")
            st.progress(float(preds[i]), text=f"{e} {cls}: {preds[i]*100:.1f}%")
    elif not models_loaded:
        st.warning("Model belum dimuat. Pastikan file model tersedia.")
    else:
        st.info("Upload gambar wajah untuk memulai prediksi.")
