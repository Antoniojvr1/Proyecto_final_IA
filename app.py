# app.py
import streamlit as st
import cv2
import numpy as np
import os
import json
import joblib
from skimage.feature import graycomatrix, graycoprops
from PIL import Image, ImageOps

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

    /* Respaldo para modo oscuro: títulos siempre en verde oscuro legible */
    .stApp h1, .stApp h2, .stApp h3 {
        color: #1b5e20;
    }

    /* Centra las imágenes y evita que se estiren más de lo necesario */
    div[data-testid="stImage"] {
        display: flex;
        justify-content: center;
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

    /* Aviso final de responsabilidad, en lenguaje sencillo */
    .aviso-final {
        background-color: rgba(255, 255, 255, 0.9);
        border-left: 6px solid #8d6e63;
        border-radius: 12px;
        padding: 20px;
        margin: 25px 0 10px 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
    }

    /* Pie de página */
    .pie-pagina {
        text-align: center;
        color: #4e6b54;
        font-size: 13px;
        margin-top: 30px;
        padding-top: 12px;
        border-top: 2px dashed #81c784;
    }
    
    /* Decoraciones adicionales */
    hr {
        border-top: 2px dashed #81c784 !important;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_assets():
    # Carga el modelo SVM, el escalador y las recomendaciones una sola vez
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

def cargar_imagen(archivo):
    """
    Abre la imagen de forma segura.
    - Corrige la orientación (las fotos del celular traen una etiqueta EXIF de giro).
    - Convierte a RGB.
    - Reduce las fotos muy grandes (máx. 1600 px) para que el análisis sea rápido.
    Devuelve la imagen, o None si no se pudo abrir.
    """
    try:
        img = Image.open(archivo)
        img = ImageOps.exif_transpose(img)   # endereza la foto según el EXIF
        img = img.convert("RGB")
        img.thumbnail((1600, 1600))          # solo reduce, nunca agranda
        return img
    except Exception as e:
        st.error(f"⚠️ No se pudo abrir la imagen. Intenta con otra foto en formato JPG o PNG. ({e})")
        return None

def firma_archivo(archivo):
    """Identifica un archivo por nombre y tamaño para detectar si cambió."""
    if archivo is None:
        return None
    return (archivo.name, archivo.size)

def mostrar_imagen_nitida(img, ancho_max=480):
    """
    Muestra una imagen sin estirarla más allá de su tamaño real.
    Si la foto es pequeña se queda pequeña pero nítida; si es muy grande
    se reduce hasta 'ancho_max' píxeles (el navegador la ajusta bien al reducir).
    """
    ancho = min(img.width, ancho_max)
    st.image(img, width=ancho)

def remove_background_grabcut(img_pil):
    """
    Quita el fondo con GrabCut y lo reemplaza por blanco.
    Devuelve una tupla: (imagen 256x256 en BGR, segmentacion_ok).
    segmentacion_ok es False cuando GrabCut dejó casi toda la imagen en blanco
    (por ejemplo, si la hoja llena el cuadro). En ese caso se devuelve la foto
    completa para no analizar una imagen vacía.
    """
    img = np.array(img_pil.convert("RGB"))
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
    except Exception:
        mask_final = mask_hsv

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_final = cv2.morphologyEx(mask_final, cv2.MORPH_CLOSE, kernel)

    # RED DE SEGURIDAD: si la máscara cubre menos del 5% de la imagen,
    # GrabCut falló. Se usa la foto completa en lugar de una imagen en blanco.
    fraccion_hoja = np.count_nonzero(mask_final) / mask_final.size
    if fraccion_hoja < 0.05:
        return img.astype('uint8'), False

    background_white = np.ones_like(img) * 255
    result = np.where(mask_final[:, :, None] == 255, img, background_white)
    return result.astype('uint8'), True  # 256x256, sin reducir

def extract_features_streamlit(img_segmented):
    # Características de color: promedio y desviación en RGB (la imagen está en BGR)
    mean_r = np.mean(img_segmented[:,:,2])
    std_r = np.std(img_segmented[:,:,2])
    mean_g = np.mean(img_segmented[:,:,1])
    std_g = np.std(img_segmented[:,:,1])
    mean_b = np.mean(img_segmented[:,:,0])
    std_b = np.std(img_segmented[:,:,0])

    # Características de color en espacio HSV
    hsv = cv2.cvtColor(img_segmented, cv2.COLOR_BGR2HSV)
    mean_h = np.mean(hsv[:,:,0])
    std_h = np.std(hsv[:,:,0])
    mean_s = np.mean(hsv[:,:,1])
    std_s = np.std(hsv[:,:,1])
    mean_v = np.mean(hsv[:,:,2])
    std_v = np.std(hsv[:,:,2])

    # Características de textura con matriz GLCM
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

# --- NUEVO: VALIDACIÓN PARA DETECTAR FOTOS QUE NO SON HOJAS ---
def porcentaje_vegetal(img_pil):
    """Fracción de píxeles con color de planta (verde, amarillo-verdoso, amarillo/café claro)."""
    small = np.array(img_pil.convert("RGB").resize((128, 128)))
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    vegetal = (h >= 20) & (h <= 95) & (s >= 40) & (v >= 40)
    return float(vegetal.mean())

def validar_hoja(img_pil, feats_scaled, model,
                 min_vegetal=0.20, max_z=5.0, max_extremos=3, min_margen=0.15):
    """
    Devuelve (estado, mensaje, metricas)
    estado: "no_hoja" | "incierto" | "ok"
    """
    metricas = {}

    # Filtro 1: color
    frac = porcentaje_vegetal(img_pil)
    metricas["% color vegetal"] = round(frac * 100, 1)
    if frac < min_vegetal:
        return "no_hoja", "La imagen casi no tiene colores de planta.", metricas

    # Filtro 2: qué tan lejos está de los datos de entrenamiento
    z = np.abs(np.asarray(feats_scaled)[0])
    n_extremos = int((z > 4).sum())
    metricas["z máximo"] = round(float(z.max()), 2)
    metricas["características extremas"] = n_extremos
    if z.max() > max_z or n_extremos >= max_extremos:
        return "atipica", "Esta hoja tiene características que el modelo no conoce.", metricas

    # Filtro 3: confianza del SVM (margen entre 1ª y 2ª clase)
    try:
        scores = np.asarray(model.decision_function(feats_scaled))
        if scores.ndim == 2 and scores.shape[1] > 1:
            top = np.sort(scores[0])[::-1]
            margen = float(top[0] - top[1])
            metricas["margen de confianza"] = round(margen, 2)
            if margen < min_margen:
                return "incierto", "El modelo no está seguro de este resultado.", metricas
    except Exception:
        pass

    return "ok", "", metricas

# --- LOGO E INTRODUCCIÓN CON ESTILO ---
st.markdown('<h1 class="nature-header">🌿 Bio-Diagnóstico Fitosanitario</h1>', unsafe_allow_html=True)
st.markdown("""
    <div style="background-color: rgba(255,255,255,0.75); padding: 18px; border-radius: 12px; margin-bottom: 25px; border: 1px solid #c8e6c9;">
        <p style="color: #1b5e20; font-size: 16px; margin: 0; font-weight: 500;">
            Analiza el estado de las hojas de tus cultivos en tiempo real utilizando inteligencia artificial avanzada. Diseñado especialmente para agrónomos y agricultores en campo.
        </p>
    </div>
""", unsafe_allow_html=True)

# --- MENÚ LATERAL: opciones avanzadas ---
# Por defecto la segmentación NO se muestra en pantalla
mostrar_segmentacion = st.sidebar.checkbox("🔍 Mostrar proceso de segmentación", value=False)
mostrar_validacion = st.sidebar.checkbox("🛠️ Mostrar valores de validación", value=False)

# --- ADQUISICIÓN DE LA IMAGEN (después del título) ---
# 1) Primero: cargar un archivo. En el celular este botón también ofrece
#    "Cámara", que usa la cámara nativa del teléfono (incluida la trasera).
st.markdown("### 📁 Importar Archivo")
archivo_subido = st.file_uploader(
    "Selecciona una imagen de hoja de guayaba (JPG, PNG, JPEG)",
    type=["jpg", "png", "jpeg"]
)

# 2) Después: la cámara, SOLO si el usuario activa el interruptor.
# Como el widget no se dibuja hasta entonces, el navegador no pide permiso
# al abrir la página y no hace falta recargar nada.
usar_camara = st.toggle("📷 Prefiero tomar una foto con la cámara")

foto_camara = None
if usar_camara:
    st.markdown("### 📸 Captura en Vivo")
    foto_camara = st.camera_input("Alinea la hoja en el centro de la pantalla", key="camera")

# --- ELEGIR LA IMAGEN MÁS RECIENTE ---
# Se compara con lo que había en la ejecución anterior y se usa la imagen que cambió.
firmas_actuales = {"archivo": firma_archivo(archivo_subido), "camara": firma_archivo(foto_camara)}
firmas_previas = st.session_state.get("firmas_previas", {"archivo": None, "camara": None})

if firmas_actuales["camara"] is not None and firmas_actuales["camara"] != firmas_previas["camara"]:
    fuente = "camara"            # se acaba de tomar una foto nueva con la cámara en vivo
elif firmas_actuales["archivo"] is not None and firmas_actuales["archivo"] != firmas_previas["archivo"]:
    fuente = "archivo"           # se acaba de subir un archivo nuevo (o foto desde Upload)
else:
    fuente = st.session_state.get("fuente_imagen")  # no hubo cambios: se mantiene la anterior

# Si la fuente recordada ya no tiene imagen, se usa la que exista
if fuente == "camara" and foto_camara is None:
    fuente = "archivo" if archivo_subido is not None else None
if fuente == "archivo" and archivo_subido is None:
    fuente = "camara" if foto_camara is not None else None

st.session_state["firmas_previas"] = firmas_actuales
st.session_state["fuente_imagen"] = fuente

uploaded_file = foto_camara if fuente == "camara" else (archivo_subido if fuente == "archivo" else None)

if uploaded_file is None:
    # Mensaje de ayuda mientras no haya ninguna imagen
    st.info("👆 Sube una foto de la hoja o activa la cámara para comenzar el análisis.")

# La imagen se abre con la función segura (orientación corregida y tamaño controlado)
img_original = cargar_imagen(uploaded_file) if uploaded_file is not None else None

if img_original is not None:

    # La segmentación se ejecuta SIEMPRE por dentro (el modelo la necesita),
    # aunque no se muestre en pantalla.
    with st.spinner("🌿 Analizando la hoja..."):
        img_seg_grande, segmentacion_ok = remove_background_grabcut(img_original)  # 256x256 (para mostrar)
        img_seg = cv2.resize(img_seg_grande, (128, 128))                           # 128x128 (para el modelo)

    # Si GrabCut no pudo separar la hoja, se avisa al usuario
    if not segmentacion_ok:
        st.warning(
            "⚠️ No fue posible separar la hoja del fondo en esta foto, por lo que se analizó la imagen completa. "
            "Para un mejor resultado, intenta con una foto donde se vea la hoja entera sobre un fondo más simple."
        )

    if mostrar_segmentacion:
        # Vista opcional: imagen original junto a la hoja segmentada
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<p style="color:#2e7d32;font-weight:bold;">📍 Imagen Original</p>', unsafe_allow_html=True)
            mostrar_imagen_nitida(img_original, ancho_max=340)
        with col2:
            titulo_seg = "✨ Hoja Segmentada (GrabCut)" if segmentacion_ok else "🖼️ Imagen analizada (sin segmentar)"
            st.markdown(f'<p style="color:#2e7d32;font-weight:bold;">{titulo_seg}</p>', unsafe_allow_html=True)
            # La imagen segmentada mide 256 px; se muestra a ese tamaño para que no se pixele
            st.image(cv2.cvtColor(img_seg_grande, cv2.COLOR_BGR2RGB), width=256)
    else:
        # Vista normal: solo la imagen original, sin mostrar el procesamiento
        st.markdown('<p style="color:#2e7d32;font-weight:bold;">📍 Imagen Analizada</p>', unsafe_allow_html=True)
        mostrar_imagen_nitida(img_original, ancho_max=480)

    if model is not None and scaler is not None:
        # Las características siempre se calculan sobre la imagen de 128x128
        feats = extract_features_streamlit(img_seg)
        feats_scaled = scaler.transform([feats])

        # --- NUEVO: validar antes de diagnosticar ---
        estado, motivo, metricas = validar_hoja(img_original, feats_scaled, model)

        if mostrar_validacion:
            st.sidebar.write(metricas)

        if estado == "no_hoja":
            st.error(
                "🚫 **No parece una hoja de guayaba.** " + motivo + "\n\n"
                "Por favor toma una foto **de cerca de una sola hoja**, con buena luz y, "
                "si es posible, sobre un fondo simple (una mesa o papel claro)."
            )
        elif estado == "atipica":
            st.warning(
                "🍃 **Parece una hoja, pero no puedo diagnosticarla con seguridad.** " + motivo + "\n\n"
                "Los colores pálidos o amarillentos con las nervaduras verdes pueden indicar "
                "**falta de nutrientes (como hierro)**, algo que este modelo no fue entrenado para reconocer. "
                "Te recomendamos consultar con un ingeniero agrónomo o técnico agrícola."
            )
        else:
            if estado == "incierto":
                st.warning(
                    "🤔 " + motivo + " Puede que la hoja tenga un problema que este modelo "
                    "no conoce (por ejemplo, falta de nutrientes o trips). "
                    "Toma el resultado de abajo con mucha cautela."
                )

            prediction = model.predict(feats_scaled)[0]

            # OJO: caterpillar_damage y spiraling_whitefly apuntan a Guava_Scab (roña)
            # solo si tu recomendaciones.json NO tiene entradas propias para ellos.
            # Si creas "Guava_Caterpillar" y "Guava_Whitefly" en el JSON, se usarán solas.
            mapping = {
                "healthy": "Guava_Healthy",
                "anthracnose": "Guava_Anthracnose",
                "red_rust": "Guava_Red_Rust",
                "caterpillar_damage": "Guava_Caterpillar" if "Guava_Caterpillar" in recomendaciones else "Guava_Scab",
                "spiraling_whitefly": "Guava_Whitefly" if "Guava_Whitefly" in recomendaciones else "Guava_Scab"
            }

            rec_key = mapping.get(str(prediction).lower(), "Guava_Healthy")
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

            # Nota aclaratoria para evitar confundir roya roja con roña (sarna)
            if rec_key == "Guava_Red_Rust":
                st.info(
                    "ℹ️ La roya roja también se conoce como **mancha algal**. "
                    "La causa un alga parásita (*Cephaleuros virescens*) y **no es lo mismo que la roña (sarna)**, "
                    "que es otra enfermedad con lesiones rugosas y levantadas."
                )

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

            # --- AVISO FINAL EN LENGUAJE SENCILLO ---
            st.markdown("""
                <div class="aviso-final">
                    <strong style="color:#5d4037;">🩺 Importante: esto es una ayuda, no un diagnóstico oficial</strong><br>
                    <span style="color:#333;">
                        Este resultado lo genera un programa de inteligencia artificial que aprendió a reconocer
                        enfermedades comparando muchas fotos de hojas de guayaba. Puede equivocarse, sobre todo si la foto
                        sale borrosa, con poca luz, o si la hoja tiene más de un problema a la vez.<br><br>
                        Antes de aplicar cualquier producto o tomar una decisión en tu cultivo, te recomendamos
                        <strong>consultar con un ingeniero agrónomo o un técnico agrícola</strong>.
                        Ellos pueden revisar tus plantas en persona y confirmar qué enfermedad tienen y cuál es el mejor tratamiento.
                    </span>
                </div>
            """, unsafe_allow_html=True)
    else:
        st.error("⚠️ Los recursos del motor de diagnóstico por IA no están disponibles.")

# --- PIE DE PÁGINA (siempre visible, al final de la app) ---
st.markdown("""
    <div class="pie-pagina">
        🌱 Proyecto de inteligencia artificial hecho con fines educativos.
    </div>
""", unsafe_allow_html=True)
