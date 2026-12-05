# app.py
from __future__ import annotations

import html
import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import timm
import torch
from PIL import Image, ImageOps

# ---------------------------------------------------------------------
# Configuración general
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Monitoreo Agrícola Inteligente - Guayaba Pro",
    page_icon="🌿",
    layout="centered",
)

MODEL_ID = "hf-hub:ixrbhii/guava-disease-convnext"
RECOMMENDATIONS_PATH = Path("recomendaciones.json")
CONFIDENCE_THRESHOLD = 0.45
MAX_IMAGE_SIDE = 1600

# En Streamlit Cloud normalmente se ejecuta en CPU. Limitar hilos evita
# que una instancia pequeña se sature por exceso de paralelismo.
try:
    torch.set_num_threads(2)
except RuntimeError:
    pass

# ---------------------------------------------------------------------
# Diseño visual original: verde natural, tarjetas y avisos
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #eef5f0 0%, #d5e8db 100%);
    }
    .stApp h1, .stApp h2, .stApp h3 {
        color: #1b5e20;
    }
    div[data-testid="stImage"] {
        display: flex;
        justify-content: center;
    }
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
        transform: scale(1.02) !important;
    }
    .nature-card {
        background-color: rgba(255, 255, 255, 0.92);
        border-left: 6px solid #4caf50;
        border-radius: 12px;
        padding: 17px;
        margin: 12px 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
        color: #26332a;
    }
    .nature-header {
        color: #1b5e20;
        font-family: Georgia, serif;
        font-weight: bold;
    }
    .aviso-final {
        background-color: rgba(255, 255, 255, 0.92);
        border-left: 6px solid #8d6e63;
        border-radius: 12px;
        padding: 20px;
        margin: 25px 0 10px 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
        color: #333333;
    }
    .intro-card {
        background-color: rgba(255,255,255,0.78);
        padding: 18px;
        border-radius: 12px;
        margin-bottom: 25px;
        border: 1px solid #c8e6c9;
        color: #1b5e20;
        font-size: 16px;
    }
    .pie-pagina {
        text-align: center;
        color: #4e6b54;
        font-size: 13px;
        margin-top: 30px;
        padding-top: 12px;
        border-top: 2px dashed #81c784;
    }
    hr { border-top: 2px dashed #81c784 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<h1 class="nature-header">🌿 Bio-Diagnóstico Fitosanitario</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="intro-card">
      Analiza fotografías de hojas de guayaba mediante un modelo de visión
      artificial. Recibe una clasificación orientativa y recomendaciones
      de manejo para apoyar la revisión del cultivo.
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Carga de recursos
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Cargando el modelo ConvNeXt desde Hugging Face...")
def load_disease_model():
    """Descarga una sola vez el modelo oficial y conserva sus etiquetas."""
    model = timm.create_model(MODEL_ID, pretrained=True)
    model.eval()
    config = timm.data.resolve_data_config({}, model=model)
    transform = timm.data.create_transform(**config)
    labels = model.pretrained_cfg.get("label_names")

    if not labels:
        raise RuntimeError(
            "El repositorio del modelo no publicó label_names en pretrained_cfg."
        )

    if len(labels) != 6:
        raise RuntimeError(
            f"Se esperaban 6 etiquetas del modelo, pero se recibieron {len(labels)}."
        )

    return model, transform, list(labels)


@st.cache_data
def load_recommendations():
    if not RECOMMENDATIONS_PATH.exists():
        return {}
    with RECOMMENDATIONS_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError("recomendaciones.json debe contener un objeto JSON.")
    return data


# Recomendaciones específicas para las clases que ConvNeXt reconoce y que
# no existen en el JSON original. Se evita atribuirles tratamientos no verificados.
FALLBACK_RECOMMENDATIONS = {
    "Rust / Leaf Spot": {
        "nombre_comun": "Roya / mancha foliar (clasificación visual)",
        "tipo": "Posible enfermedad foliar",
        "manejo_cultural": (
            "Retirar hojas muy afectadas cuando sea apropiado, evitar mantener "
            "el follaje mojado durante largos periodos y mejorar la aireación."
        ),
        "alternativa_botanica": (
            "No aplicar preparados caseros sin confirmar primero el agente causal. "
            "Solicitar identificación local antes de elegir una alternativa."
        ),
        "control_quimico": (
            "No seleccionar un fungicida únicamente por esta predicción. "
            "Confirmar el diagnóstico y utilizar solo productos registrados "
            "para guayaba en la localidad."
        ),
    },
    "Tea Mosquito Bug / Thrips": {
        "nombre_comun": "Posible daño asociado a chinche del té / trips",
        "tipo": "Posible daño por insectos",
        "manejo_cultural": (
            "Inspeccionar el envés de las hojas, brotes tiernos y frutos; "
            "buscar insectos, huevos y lesiones recientes. Registrar la incidencia."
        ),
        "alternativa_botanica": (
            "Priorizar el monitoreo y la identificación del insecto. No aplicar "
            "extractos o jabones sin verificar que sean adecuados para el cultivo."
        ),
        "control_quimico": (
            "Si se confirma una plaga y el daño lo justifica, consultar a un "
            "técnico sobre productos registrados y respetar etiqueta y periodo de carencia."
        ),
    },
    "Multiple Diseases": {
        "nombre_comun": "Posibles síntomas de múltiples enfermedades",
        "tipo": "Condición mixta por confirmar",
        "manejo_cultural": (
            "Revisar varias hojas y plantas, separar muestras con síntomas distintos "
            "y retirar material severamente afectado cuando sea seguro hacerlo."
        ),
        "alternativa_botanica": (
            "No recomendar un tratamiento único: primero se deben identificar "
            "los problemas presentes, ya que pueden requerir manejos diferentes."
        ),
        "control_quimico": (
            "No aplicar mezclas de productos basándose solo en esta clasificación. "
            "Solicitar diagnóstico técnico antes de cualquier intervención."
        ),
    },
    "YLD": {
        "nombre_comun": "Categoría YLD del conjunto de entrenamiento",
        "tipo": "Categoría del modelo por confirmar",
        "manejo_cultural": (
            "La etiqueta YLD se conserva tal como aparece en el conjunto de datos "
            "del modelo. Revisar la planta completa y documentar los síntomas."
        ),
        "alternativa_botanica": (
            "No es posible asignar una alternativa botánica confiable sin conocer "
            "el significado y agente causal de esta categoría."
        ),
        "control_quimico": (
            "No aplicar agroquímicos por esta etiqueta. Consultar a un profesional "
            "para confirmar qué representa YLD en el caso observado."
        ),
    },
}

# Traducción visual de la clase a la clave de recomendaciones existentes.
def get_recommendation(label: str, recommendations: dict) -> dict:
    normalized = label.strip().lower()

    if normalized == "healthy":
        key = "Guava_Healthy"
    elif normalized == "anthracnose":
        key = "Guava_Anthracnose"
    elif normalized in {"rust / leaf spot", "rust/leaf spot"}:
        # La recomendación antigua de roya roja se refiere específicamente a
        # Cephaleuros virescens. No se asigna automáticamente a esta clase amplia.
        return FALLBACK_RECOMMENDATIONS["Rust / Leaf Spot"]
    else:
        return FALLBACK_RECOMMENDATIONS.get(
            label,
            {
                "nombre_comun": label,
                "tipo": "Clasificación del modelo",
                "manejo_cultural": (
                    "Inspeccionar otras hojas y plantas y documentar los síntomas "
                    "antes de decidir un tratamiento."
                ),
                "alternativa_botanica": (
                    "No hay una recomendación específica validada para esta etiqueta."
                ),
                "control_quimico": (
                    "No aplicar productos únicamente por esta predicción; confirmar "
                    "el diagnóstico con un profesional agrícola."
                ),
            },
        )

    return recommendations.get(key) or FALLBACK_RECOMMENDATIONS.get(
        label, FALLBACK_RECOMMENDATIONS["Multiple Diseases"]
    )


# ---------------------------------------------------------------------
# Lectura segura y preparación de imagen
# ---------------------------------------------------------------------
def load_uploaded_image(uploaded_file):
    try:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
        return image
    except Exception:
        st.error(
            "No se pudo abrir la imagen. Intenta con otra fotografía JPG o PNG."
        )
        return None


def segment_for_preview(image: Image.Image):
    """Segmentación opcional solo para mostrar; no altera la entrada de ConvNeXt."""
    rgb = np.array(image.resize((256, 256)))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Máscara inicial aproximada para distinguir vegetación del fondo.
    mask = cv2.inRange(
        hsv,
        np.array([20, 20, 20], dtype=np.uint8),
        np.array([100, 255, 255], dtype=np.uint8),
    )

    gc_mask = np.where(mask > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype("uint8")
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(
            bgr,
            gc_mask,
            None,
            bgd_model,
            fgd_model,
            3,
            cv2.GC_INIT_WITH_MASK,
        )
        final_mask = np.where(
            (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
        ).astype("uint8")
        if np.count_nonzero(final_mask) < final_mask.size * 0.05:
            return None
        white = np.full_like(bgr, 255)
        result = np.where(final_mask[:, :, None] == 255, bgr, white)
        return cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    except cv2.error:
        return None


def image_quality_messages(image: Image.Image):
    """Controles básicos; no sustituyen un detector especializado de calidad."""
    messages = []
    width, height = image.size

    if min(width, height) < 160:
        messages.append(
            "La imagen tiene poca resolución. Intenta tomar una fotografía más cercana."
        )

    gray = np.asarray(image.convert("L"), dtype=np.float32)
    brightness = float(gray.mean())
    if brightness < 45:
        messages.append("La fotografía parece oscura; utiliza luz natural.")
    elif brightness > 225:
        messages.append("La fotografía parece sobreexpuesta; evita el reflejo directo.")

    if min(width, height) > 0 and max(width, height) / min(width, height) > 3.5:
        messages.append(
            "La imagen es muy alargada. Procura encuadrar una hoja completa."
        )

    return messages


@torch.inference_mode()
def predict(image: Image.Image, model, transform, labels):
    tensor = transform(image).unsqueeze(0)
    logits = model(tensor)
    probabilities = torch.softmax(logits[0].float(), dim=0)
    values, indices = torch.topk(probabilities, k=min(3, len(labels)))

    results = [
        (labels[int(index)], float(value))
        for value, index in zip(values, indices)
    ]
    return results


# ---------------------------------------------------------------------
# Captura de imagen: archivo o cámara
# ---------------------------------------------------------------------
st.sidebar.markdown("### ⚙️ Opciones")
show_segmentation = st.sidebar.checkbox(
    "🔍 Mostrar proceso de segmentación", value=False
)

st.markdown("### 📁 Importar archivo")
uploaded_file = st.file_uploader(
    "Selecciona una imagen de hoja de guayaba (JPG, PNG o JPEG)",
    type=["jpg", "jpeg", "png"],
)

use_camera = st.toggle("📷 Prefiero tomar una foto con la cámara")
camera_file = None
if use_camera:
    st.markdown("### 📸 Captura en vivo")
    camera_file = st.camera_input(
        "Alinea la hoja en el centro de la pantalla", key="guava_camera"
    )

# La selección de cámara tiene prioridad si se acaba de tomar una foto.
# Si no hay foto de cámara, se utiliza el archivo cargado.
selected_file = camera_file if camera_file is not None else uploaded_file

if selected_file is None:
    st.info("👆 Sube una fotografía o activa la cámara para comenzar el análisis.")
else:
    image = load_uploaded_image(selected_file)

    if image is not None:
        st.markdown(
            '<p style="color:#2e7d32;font-weight:bold;">📍 Imagen analizada</p>',
            unsafe_allow_html=True,
        )
        st.image(image, caption="Hoja cargada para el análisis", width=480)

        for warning in image_quality_messages(image):
            st.warning(warning)

        if show_segmentation:
            preview = segment_for_preview(image)
            if preview is None:
                st.info(
                    "No se pudo generar una segmentación de vista previa confiable. "
                    "El modelo analizará la fotografía original."
                )
            else:
                st.markdown("**Vista previa de segmentación (solo visual)**")
                st.image(preview, width=320)

        try:
            model, transform, labels = load_disease_model()
            recommendations = load_recommendations()

            with st.spinner("🌿 Analizando patrones de la hoja..."):
                results = predict(image, model, transform, labels)

            predicted_label, confidence = results[0]
            recommendation = get_recommendation(predicted_label, recommendations)

            st.markdown("---")
            st.markdown(
                '<h2 class="nature-header">📊 Resultado del análisis</h2>',
                unsafe_allow_html=True,
            )

            if confidence < CONFIDENCE_THRESHOLD:
                st.warning(
                    f"El modelo no alcanzó el nivel orientativo de confianza "
                    f"({confidence * 100:.1f} %). No tomes esta clasificación como "
                    "diagnóstico. Intenta con una foto más clara, cercana y enfocada."
                )
            elif predicted_label == "Healthy":
                st.success("🌿 La clasificación principal corresponde a una hoja sana.")
            else:
                st.warning(
                    "⚠️ Se detectó una categoría asociada a posibles síntomas. "
                    "Revisa las recomendaciones y confirma el resultado en campo."
                )

            st.metric(
                label="Clasificación principal",
                value=recommendation["nombre_comun"],
                delta=f"Confianza del modelo: {confidence * 100:.2f} %",
                delta_color="off",
            )

            st.markdown("**Tres categorías con mayor puntuación**")
            for label, score in results:
                st.write(f"{label}: **{score * 100:.2f} %**")
                st.progress(min(max(score, 0.0), 1.0))

            # Retroalimentación específica por categoría.
            st.markdown(
                '<h3 class="nature-header">📋 Prescripción de mitigación agrícola</h3>',
                unsafe_allow_html=True,
            )
            safe_fields = [
                ("🚜 1. Práctica cultural requerida", "manejo_cultural"),
                ("🌱 2. Alternativa ecológica / botánica", "alternativa_botanica"),
                ("🛡️ 3. Control químico responsable", "control_quimico"),
            ]
            for title, key in safe_fields:
                value = html.escape(str(recommendation.get(key, "Sin información disponible.")))
                st.markdown(
                    f"""
                    <div class="nature-card">
                      <strong style="color:#1b5e20;">{title}</strong><br>
                      <span>{value}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if predicted_label == "Rust / Leaf Spot":
                st.info(
                    "La categoría del modelo agrupa roya y manchas foliares. "
                    "No permite confirmar por sí sola que se trate de roya roja "
                    "causada por Cephaleuros virescens."
                )
            elif predicted_label == "YLD":
                st.info(
                    "YLD es una etiqueta conservada del conjunto de entrenamiento. "
                    "No se expande ni se interpreta aquí porque el modelo no aporta "
                    "una definición clínica suficiente."
                )
            elif predicted_label == "Multiple Diseases":
                st.info(
                    "Esta clase indica posibles síntomas múltiples. Una sola foto "
                    "no permite identificar de forma independiente cada agente causal."
                )

            # Retroalimentación del usuario para evaluar la utilidad de la predicción.
            st.markdown("### 💬 ¿El resultado coincide con lo que observas?")
            feedback = st.radio(
                "Tu valoración ayuda a revisar el funcionamiento del sistema.",
                ["Sí, parece correcto", "No estoy seguro/a", "No coincide con la hoja"],
                horizontal=True,
                key="prediction_feedback",
            )
            if st.button("Enviar retroalimentación"):
                st.session_state["last_feedback"] = feedback
                st.success("¡Gracias! Tu valoración quedó registrada durante esta sesión.")
            if "last_feedback" in st.session_state:
                st.caption(f"Última valoración de esta sesión: {st.session_state['last_feedback']}")

            st.markdown(
                """
                <div class="aviso-final">
                  <strong style="color:#5d4037;">
                    🩺 Importante: esto es una ayuda, no un diagnóstico oficial
                  </strong><br>
                  Este resultado es una predicción de inteligencia artificial basada
                  en patrones visuales. Puede equivocarse, especialmente si la foto
                  está borrosa, tiene poca luz, muestra más de un problema o pertenece
                  a una condición que el modelo no aprendió. La confianza mostrada
                  no equivale a una probabilidad clínica de enfermedad.
                  <br><br>
                  Antes de aplicar cualquier producto o tomar decisiones en el cultivo,
                  consulta con un ingeniero agrónomo o técnico agrícola que pueda
                  revisar la planta y confirmar el diagnóstico.
                </div>
                """,
                unsafe_allow_html=True,
            )

        except Exception as error:
            st.error(
                "No fue posible completar el análisis. Verifica la conexión de "
                "Streamlit Cloud con Hugging Face y las dependencias instaladas."
            )
            st.exception(error)

# ---------------------------------------------------------------------
# Pie de página
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="pie-pagina">
      🌱 Proyecto de inteligencia artificial con fines educativos.<br>
      Modelo ConvNeXt: ixrbhii/guava-disease-convnext · Licencia CC-BY-4.0
    </div>
    """,
    unsafe_allow_html=True,
)
