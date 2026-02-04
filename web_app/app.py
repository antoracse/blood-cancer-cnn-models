import os
import gdown
import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

from tensorflow.keras.applications import MobileNetV2, ResNet50, EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.resnet import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.makedirs("../models", exist_ok=True)

# --------------------------------------------------
# SAFE MODEL LOADER (NO NOTEBOOK CHANGE)
# --------------------------------------------------
def safe_load_model(model_type, path):
    # Try full model first
    try:
        return tf.keras.models.load_model(path, compile=False)
    except:
        pass

    # Try weight-only only if architecture is known
    try:
        if model_type == "MobileNet":
            base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(150,150,3))
        elif model_type == "ResNet50":
            base = ResNet50(weights='imagenet', include_top=False, input_shape=(150,150,3))
        elif model_type == "EfficientNet":
            base = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(150,150,3))
        else:
            return None

        x = GlobalAveragePooling2D()(base.output)
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.5)(x)
        output = Dense(4, activation='softmax')(x)
        model = Model(base.input, output)

        model.load_weights(path)
        return model
    except:
        st.warning(f"{model_type} could not be loaded safely.")
        return None

# --------------------------------------------------
# GOOGLE DRIVE IDS & PATHS (UNCHANGED)
# --------------------------------------------------
vgg_id = "15qcOHIajBZYg4owrmVlpg0V5Jf-Yxu1s"
mobilenet_id = "1naa2qa0_6zYHGe_SsbXEC6LlzCZr8y0q"
resnet_id = "1oZspUe-G_iZKo5NIe9RRJ4NofbQHv-HC"
efficient_id = "1reA0cBoPqdo5WNbmG4gJOshQND_dOS9T"
unet_id = "1yE9oqgJTO3XFteCRn-qzEsTzZRejDBXh"

vgg_path = "../models/vgg16_model.h5"
mobilenet_path = "../models/MobileNetV2_model.h5"
resnet_path = "../models/ResNet50_model.h5"
efficient_path = "../models/EfficientNetB0_weights.h5"
unet_path = "../models/Custom_unet_model.h5"

def download_if_not_exists(path, file_id):
    if not os.path.exists(path):
        gdown.download(f"https://drive.google.com/uc?id={file_id}", path, quiet=False)

download_if_not_exists(vgg_path, vgg_id)
download_if_not_exists(unet_path, unet_id)
download_if_not_exists(mobilenet_path, mobilenet_id)
download_if_not_exists(resnet_path, resnet_id)
download_if_not_exists(efficient_path, efficient_id)

# --------------------------------------------------
# UI TITLE
# --------------------------------------------------
st.markdown(
    "<h1 style='text-align:center;color:#FFD700;'>Automate Blood Cell Cancer Classification</h1>",
    unsafe_allow_html=True
)

# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------
@st.cache_resource
def load_all_models():
    vgg = tf.keras.models.load_model(vgg_path, compile=False)
    unet = tf.keras.models.load_model(unet_path, compile=False)

    mobilenet = safe_load_model("MobileNet", mobilenet_path)
    resnet = safe_load_model("ResNet50", resnet_path)
    efficientnet = safe_load_model("EfficientNet", efficient_path)

    return vgg, unet, mobilenet, resnet, efficientnet

Vgg_model, Unet_model, Mobile_model, Res_model, Eff_model = load_all_models()

# --------------------------------------------------
# NOTEBOOK-CONSISTENT PREPROCESSING
# --------------------------------------------------
def prepare_image(img, model_type):
    img = img.convert("RGB").resize((150,150))
    arr = np.array(img).astype(np.float32)

    if model_type == "MobileNet":
        arr = mobilenet_preprocess(arr)
    elif model_type == "ResNet50":
        arr = resnet_preprocess(arr)
    elif model_type == "EfficientNet":
        arr = effnet_preprocess(arr)
    else:
        arr /= 255.0

    return np.expand_dims(arr, axis=0)

# --------------------------------------------------
# LABELS (FROM NOTEBOOK)
# --------------------------------------------------
labels = [
    "Benign",
    "[Malignant] early Pre-B",
    "[Malignant] Pre-B",
    "[Malignant] Pro-B"
]

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.title("Upload an Image")
uploaded_file = st.sidebar.file_uploader(
    "", type=["png","jpg","jpeg"], label_visibility="hidden"
)
predict_btn = st.sidebar.button("Predict")

# --------------------------------------------------
# PREDICTION FUNCTIONS (ALL SAME LOGIC)
# --------------------------------------------------
def predict_classifier(model, img, m_type):
    if model is None:
        return "Model unavailable", 0.0

    x = prepare_image(img, m_type)
    pred = model.predict(x)

    # U-Net inspired classifier safety
    if pred.ndim != 2 or pred.shape[1] != 4:
        return "Model output not class-based", 0.0

    idx = np.argmax(pred[0])
    return labels[idx], pred[0][idx] * 100

# --------------------------------------------------
# OUTPUT
# --------------------------------------------------
if predict_btn and uploaded_file:
    img_pil = Image.open(uploaded_file)

    st.divider()
    st.subheader("Classification Results")

    col1, col2 = st.columns([1.2,2])

    with col1:
        st.image(img_pil, caption="Uploaded Image", use_container_width=True)

    with col2:
        c1, c2 = st.columns(2)

        vgg_l, vgg_s = predict_classifier(Vgg_model, img_pil, "VGG")
        mob_l, mob_s = predict_classifier(Mobile_model, img_pil, "MobileNet")
        eff_l, eff_s = predict_classifier(Eff_model, img_pil, "EfficientNet")
        res_l, res_s = predict_classifier(Res_model, img_pil, "ResNet50")
        un_l, un_s = predict_classifier(Unet_model, img_pil, "Unet")  # same normalization

        with c1:
            st.info(f"**VGG16:** {vgg_l} ({vgg_s:.2f}%)")
            st.info(f"**MobileNet:** {mob_l} ({mob_s:.2f}%)")
            st.info(f"**EfficientNet:** {eff_l} ({eff_s:.2f}%)")

        with c2:
            st.info(f"**U-Net Inspired:** {un_l} ({un_s:.2f}%)")
            st.info(f"**ResNet50:** {res_l} ({res_s:.2f}%)")
