import streamlit as st
import cv2
import numpy as np
import os
import json
import joblib
from skimage.feature import graycomatrix, graycoprops
from PIL import Image

st.set_page_config(
    page_title="Monitoreo Agrícola Inteligente - Guayaba Pro",
    page_icon="🌿",
    layout="centered"
)

# --- ESTILO PREMIUM INSPIRADO EN LA NATURALEZA (CSS) ---
st.markdown("""
    <style>
    /* Fondo de la aplicación y degradados */
    .stApp {
        background: linear-gradient(135deg, #eef5f0 0%, #d5e8db 100%);
    }
    
    /* Tarjetas y contenedores con diseño orgánico */
    div.stButton > button:first-child {
        background-color: #2e7d32 !important;
        color: white !important;
        border-radius: 20px !important;
        border: none !important;
        box-shadow: 0px 4px 10px rgba(46, 125, 50, 0.3) !important;
        font-weight: bold !important;
        transition: all 0.3s ease !important;
    }
    div.stButton > button:first-child:hover {
        background-color: #1b5e20 !important;
        transform: scale(1.05) !important;
    }
    
    /* Contenedores personalizados para métricas o alertas */
    .nature-card {
        background-color: rgba(255, 255, 255, 0.9);
        border-left: 6px solid #4caf50;
        border-radius: 12px;
        padding: 20px;
        margin: 15px 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
    }
    
    .nature-header {
        color: #1b5e20;
        font-family: 'Georgia', serif;
        font-weight: bold;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.1);
    }
    
    /* Decoraciones adicionales */
    hr {
        border-top: 2px dashed #81c784 !important;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_assets():
    try:
        model = joblib.load('modelo_svm.pkl')
        scaler = joblib.load('scaler.pkl')
        with open('recomendaciones.json', 'r', encoding='utf-8') as f:
            recs = json.load(f)
        return model, scaler, recs
    except Exception as e:
        st.error(f"Error cargando recursos: {e}")
        return None, None, None

model, scaler, recomendaciones = load_assets()

def remove_background_grabcut(img_pil, target_size=(128, 128)):
    img = np.array(img_pil)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, (256, 256))

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_bound = np.array([0, 10, 10])
    upper_bound = np.array([180, 255, 240])
    mask_hsv = cv2.inRange(hsv, lower_bound, upper_bound)

    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)
    h, w = img.shape[:2]
    rect = (int(w*0.1), int(h*0.1), int(w*0.8), int(h*0.8))

    mask_gc = np.zeros(img.shape[:2], np.uint8)
    mask_gc[mask_hsv == 0] = cv2.GC_BGD
    mask_gc[mask_hsv == 255] = cv2.GC_PR_FGD

    try:
        cv2.grabCut(img, mask_gc, rect, bgdModel, fgdModel, 3, cv2.GC_INIT_WITH_RECT)
        mask_final = np.where((mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD), 255, 0).astype('uint8')
    except:
        mask_final = mask_hsv

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_final = cv2.morphologyEx(mask_final, cv2.MORPH_CLOSE, kernel)

    background_white = np.ones_like(img) * 255
    result = np.where(mask_final[:, :, None] == 255, img, background_white)
    result_resized = cv2.resize(result, target_size)
    return result_resized

def extract_features_streamlit(img_segmented):
    mean_r = np.mean(img_segmented[:,:,2])
    std_r = np.std(img_segmented[:,:,2])
    mean_g = np.mean(img_segmented[:,:,1])
    std_g = np.std(img_segmented[:,:,1])
    mean_b = np.mean(img_segmented[:,:,0])
    std_b = np.std(img_segmented[:,:,0])

    hsv = cv2.cvtColor(img_segmented, cv2.COLOR_BGR2HSV)
    mean_h = np.mean(hsv[:,:,0])
    std_h = np.std(hsv[:,:,0])
    mean_s = np.mean(hsv[:,:,1])
    std_s = np.std(hsv[:,:,1])
    mean_v = np.mean(hsv[:,:,2])
    std_v = np.std(hsv[:,:,2])

    gray = cv2.cvtColor(img_segmented, cv2.COLOR_BGR2GRAY)
    glcm = graycomatrix(gray, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], levels=256, symmetric=True, normed=True)

    contrast = graycoprops(glcm, 'contrast')[0, 0]
    dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]
    ASM = graycoprops(glcm, 'ASM')[0, 0]

    return [
        mean_r, std_r, mean_g, std_g, mean_b, std_b,
        mean_h, std_h, mean_s, std_s, mean_v, std_v,
        contrast, dissimilarity, homogeneity, energy, correlation, ASM
    ]

# --- LOGO E INTRODUCCIÓN CON ESTILO ---
st.markdown('<h1 class="nature-header">🌿 Bio-Diagnóstico Fitosanitario</h1>', unsafe_allow_html=True)
st.markdown("""
    <div style="background-color: rgba(255,255,255,0.75); padding: 18px; border-radius: 12px; margin-bottom: 25px; border: 1px solid #c8e6c9;">
        <p style="color: #1b5e20; font-size: 16px; margin: 0; font-weight: 500;">
            Analiza el estado de las hojas de tus cultivos en tiempo real utilizando inteligencia artificial avanzada. Diseñado especialmente para agrónomos y agricultores en campo.
        </p>
    </div>
""", unsafe_allow_html=True)

# --- PANEL DE SELECCIÓN DE CAPTURA Y CÁMARA ---
opcion = st.sidebar.radio(
    "⚙️ Método de Adquisición:", 
    ("📷 Cámara del Dispositivo", "📁 Cargar Archivo")
)

uploaded_file = None

if opcion == "📷 Cámara del Dispositivo":
    # Habilitar opción para alternar entre cámara trasera ("environment") y frontal ("user")
    dispositivo = st.sidebar.radio(
        "📸 Seleccionar Lente de Cámara:",
        ("Trasera (Recomendada para campo)", "Frontal (Selfies/Pruebas)")
    )
    
    # Mapeo a parámetros nativos soportados de forma estándar
    facing_mode = "environment" if "Trasera" in dispositivo else "user"
    
    st.markdown("### 📸 Captura en Vivo")
    uploaded_file = st.camera_input("Alinea la hoja en el centro de la pantalla", key="camera", disabled=False)

else:
    st.markdown("### 📁 Importar Archivo")
    uploaded_file = st.file_uploader("Selecciona una imagen de hoja de guayaba (JPG, PNG, JPEG)", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    img_original = Image.open(uploaded_file)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<p style="color:#2e7d32;font-weight:bold;">📍 Imagen Original</p>', unsafe_allow_html=True)
        st.image(img_original, use_container_width=True)

    with st.spinner("🌿 Extrayendo la hoja mediante GrabCut..."):
        img_seg = remove_background_grabcut(img_original)
        img_seg_rgb = cv2.cvtColor(img_seg, cv2.COLOR_BGR2RGB)

    with col2:
        st.markdown('<p style="color:#2e7d32;font-weight:bold;">✨ Hoja Segmentada (GrabCut)</p>', unsafe_allow_html=True)
        st.image(img_seg_rgb, use_container_width=True)

    if model is not None and scaler is not None:
        feats = extract_features_streamlit(img_seg)
        feats_scaled = scaler.transform([feats])
        prediction = model.predict(feats_scaled)[0]

        mapping = {
            "healthy": "Guava_Healthy",
            "anthracnose": "Guava_Anthracnose",
            "red_rust": "Guava_Red_Rust",
            "caterpillar_damage": "Guava_Scab",
            "spiraling_whitefly": "Guava_Scab"
        }

        rec_key = mapping.get(prediction.lower(), "Guava_Healthy")
        info = recomendaciones.get(rec_key, recomendaciones["Guava_Healthy"])

        # Contenedor de diagnóstico con temática de naturaleza
        color_alert = "#c8e6c9" if info['tipo'] == "Saludable" else "#ffecb3"
        border_alert = "#4caf50" if info['tipo'] == "Saludable" else "#ffb300"
        icon_alert = "✅" if info['tipo'] == "Saludable" else "⚠️"

        st.markdown(f"""
            <div style="background-color: {color_alert}; border-left: 6px solid {border_alert}; border-radius: 8px; padding: 15px; margin: 20px 0;">
                <h3 style="margin: 0; color: #1b5e20;">{icon_alert} Diagnóstico de Campo: {info['nombre_comun']}</h3>
                <p style="margin: 5px 0 0 0; font-weight: bold; color: #2e7d32;">Tipo de Condición: {info['tipo']}</p>
            </div>
        """, unsafe_allow_html=True)

        # Recomendaciones Agronómicas
        st.markdown('<h3 class="nature-header">📋 Prescripción de Mitigación Agrícola</h3>', unsafe_allow_html=True)
        
        st.markdown(f"""
            <div class="nature-card">
                <strong style="color:#1b5e20;">🚜 1. Práctica Cultural Requerida:</strong><br>
                <span style="color:#333;">{info['manejo_cultural']}</span>
            </div>
            <div class="nature-card">
                <strong style="color:#1b5e20;">🧪 2. Alternativa Ecológica / Botánica:</strong><br>
                <span style="color:#333;">{info['alternativa_botanica']}</span>
            </div>
            <div class="nature-card">
                <strong style="color:#1b5e20;">🛡️ 3. Control Químico Responsable:</strong><br>
                <span style="color:#333;">{info['control_quimico']}</span>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.error("⚠️ Los recursos del motor de diagnóstico por IA no están disponibles.")
