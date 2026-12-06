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


# Etiquetas pensadas para agricultores. Se conserva la etiqueta original
# internamente para no alterar el orden de salida del modelo.
CLASS_DISPLAY = {
    "Healthy": "Hoja aparentemente sana",
    "Rust / Leaf Spot": "Mancha algácea o posible roya roja",
    "Tea Mosquito Bug / Thrips": "Posible daño por trips",
    "Anthracnose": "Antracnosis",
    "Multiple Diseases": "Posibles síntomas de varias enfermedades",
    "YLD": "Otra condición foliar por identificar (YLD)",
}

CLASS_EXPLANATIONS = {
    "Healthy": (
        "El modelo encontró más características parecidas a las hojas sanas "
        "de sus imágenes de entrenamiento. Esto no descarta manchas pequeñas "
        "ni deficiencias nutricionales."
    ),
    "Rust / Leaf Spot": (
        "El modelo agrupa roya y manchas foliares en una misma categoría. "
        "Puede ser compatible con mancha algácea o roya roja, pero la fotografía "
        "por sí sola no confirma que el agente sea Cephaleuros virescens."
    ),
    "Tea Mosquito Bug / Thrips": (
        "El modelo agrupa señales asociadas a chinche del té y trips. "
        "Se recomienda revisar el envés de las hojas y los brotes para confirmar "
        "si hay trips u otro insecto."
    ),
    "Anthracnose": (
        "Clasificación compatible con antracnosis. Conviene revisar otras hojas "
        "y frutos y confirmar el diagnóstico en campo."
    ),
    "Multiple Diseases": (
        "El modelo encontró patrones que asocia con más de una enfermedad. "
        "Una sola fotografía no permite identificar por separado cada causa."
    ),
    "YLD": (
        "YLD es el nombre de una categoría del conjunto de entrenamiento. "
        "No se dispone de una definición suficientemente confirmada para "
        "traducirla a una enfermedad concreta."
    ),
}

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
    /* NUEVO: cuadro con el nombre de la posible enfermedad */
    .diagnostico-box {
        background-color: #ffecb3;
        border-left: 6px solid #ffb300;
        border-radius: 8px;
        padding: 15px;
        margin: 15px 0;
        color: #333333;
    }
    .diagnostico-box h3 {
        margin: 0 0 6px 0;
        color: #1b5e20;
    }
    .diagnostico-box p {
        margin: 4px 0 0 0;
        color: #333333;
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
        "nombre_comun": "Mancha algácea o posible roya roja",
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
        "nombre_comun": "Posible daño por trips u otros insectos chupadores",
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
        "nombre_comun": "Posibles síntomas de varias enfermedades",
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
        "nombre_comun": "Otra condición foliar por identificar (YLD)",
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

    # Devolvemos las seis puntuaciones para que la evaluación secundaria
    # pueda comparar todas las clases, no solo las tres primeras.
    results = [
        (labels[index], float(probabilities[index]))
        for index in range(len(labels))
    ]
    return sorted(results, key=lambda item: item[1], reverse=True)


def evaluate_prediction(results):
    """
    Segunda evaluación heurística cuando gana 'Multiple Diseases'.

    No es un segundo modelo ni una confirmación clínica: busca una clase
    específica con puntuación suficiente y separación respecto a la siguiente.
    Los umbrales deben validarse con fotos reales etiquetadas por un agrónomo.
    """
    scores = dict(results)
    initial_label, initial_score = results[0]

    decision = {
        "label": initial_label,
        "score": initial_score,
        "status": "direct",
        "candidate": None,
        "candidate_score": None,
    }

    if initial_label != "Multiple Diseases":
        return decision

    specific_classes = [
        (label, score)
        for label, score in results
        if label not in {"Multiple Diseases", "Healthy", "YLD"}
    ]

    if not specific_classes:
        decision.update({"status": "uncertain", "label": None})
        return decision

    candidate_label, candidate_score = specific_classes[0]
    next_score = specific_classes[1][1] if len(specific_classes) > 1 else 0.0
    margin = candidate_score - next_score

    # Umbrales conservadores iniciales, no calibrados clínicamente.
    # Exigimos puntuación candidata >= 35 % y ventaja >= 10 puntos.
    if candidate_score >= 0.35 and margin >= 0.10:
        decision.update({
            "label": candidate_label,
            "score": candidate_score,
            "status": "secondary_candidate",
            "candidate": candidate_label,
            "candidate_score": candidate_score,
        })
    else:
        decision.update({
            "label": None,
            "score": initial_score,
            "status": "uncertain",
            "candidate": candidate_label,
            "candidate_score": candidate_score,
        })

    return decision


def file_signature(file):
    """NUEVO: identifica un archivo por nombre y tamaño para saber si cambió."""
    if file is None:
        return None
    return (file.name, file.size)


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

# NUEVO: se analiza SIEMPRE la imagen más reciente, ya sea subida con Upload
# (incluida la foto tomada con la cámara del celular) o tomada con la cámara en vivo.
current_signatures = {
    "upload": file_signature(uploaded_file),
    "camera": file_signature(camera_file),
}
previous_signatures = st.session_state.get(
    "previous_signatures", {"upload": None, "camera": None}
)

if current_signatures["camera"] is not None and current_signatures["camera"] != previous_signatures["camera"]:
    image_source = "camera"      # se acaba de tomar una foto con la cámara en vivo
elif current_signatures["upload"] is not None and current_signatures["upload"] != previous_signatures["upload"]:
    image_source = "upload"      # se acaba de subir un archivo nuevo
else:
    image_source = st.session_state.get("image_source")   # sin cambios: se mantiene la anterior

# Si la fuente recordada ya no tiene imagen, se usa la que exista
if image_source == "camera" and camera_file is None:
    image_source = "upload" if uploaded_file is not None else None
if image_source == "upload" and uploaded_file is None:
    image_source = "camera" if camera_file is not None else None

st.session_state["previous_signatures"] = current_signatures
st.session_state["image_source"] = image_source

if image_source == "camera":
    selected_file = camera_file
elif image_source == "upload":
    selected_file = uploaded_file
else:
    selected_file = None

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

            initial_label, initial_confidence = results[0]
            decision = evaluate_prediction(results)
            predicted_label = decision["label"]
            confidence = decision["score"]

            second_label, second_score = results[1] if len(results) > 1 else ("", 0.0)

            # Si "sana" queda primera pero otra clase de enfermedad tiene una
            # puntuación cercana, evitamos mostrar un diagnóstico tranquilizador.
            ambiguous_healthy = (
                initial_label == "Healthy"
                and second_label != "Healthy"
                and second_score >= 0.20
                and (initial_confidence - second_score) <= 0.18
            )
            low_confidence = initial_confidence < CONFIDENCE_THRESHOLD

            # NUEVO: enfermedad específica con la puntuación más alta
            # (se ignoran "Healthy", "Multiple Diseases" y "YLD").
            best_specific_label, best_specific_score = next(
                (
                    (label, score)
                    for label, score in results
                    if label not in {"Healthy", "Multiple Diseases", "YLD"}
                ),
                (None, 0.0),
            )

            # NUEVO: nombre de la "posible enfermedad" que SIEMPRE se muestra
            # (excepto cuando el modelo está claramente inclinado hacia hoja sana).
            if decision["status"] == "secondary_candidate":
                possible_label = predicted_label
            elif decision["status"] == "uncertain":
                possible_label = decision["candidate"] or best_specific_label
            elif predicted_label == "Healthy":
                possible_label = (
                    best_specific_label if (ambiguous_healthy or low_confidence) else None
                )
            else:
                possible_label = predicted_label

            # NUEVO: las recomendaciones corresponden a la posible enfermedad mostrada.
            if possible_label is not None:
                recommendation = get_recommendation(possible_label, recommendations)
            else:
                recommendation = get_recommendation("Healthy", recommendations)

            if decision["status"] == "uncertain":
                headline = "Tu hoja presenta señales que necesitan una revisión más detallada"
            elif decision["status"] == "secondary_candidate":
                headline = (
                    "La señal más marcada es compatible con "
                    + CLASS_DISPLAY.get(predicted_label, "una condición foliar")
                )
            elif low_confidence or ambiguous_healthy:
                headline = "No podemos confirmar qué tiene la hoja todavía"
            elif predicted_label == "Healthy":
                headline = "Tu hoja parece estar sana"
            elif predicted_label == "Anthracnose":
                headline = "Tu hoja presenta señales compatibles con antracnosis"
            elif predicted_label == "Rust / Leaf Spot":
                headline = "Tu hoja presenta señales compatibles con mancha algácea o roya roja"
            elif predicted_label == "Tea Mosquito Bug / Thrips":
                headline = "Tu hoja podría presentar daños asociados a trips"
            elif predicted_label == "Multiple Diseases":
                headline = "Tu hoja presenta señales que necesitan una revisión más detallada"
            else:
                headline = "Tu hoja presenta una condición que debemos identificar mejor"

            st.markdown(
                f'<h2 class="nature-header">🍃 {html.escape(headline)}</h2>',
                unsafe_allow_html=True,
            )

            # NUEVO: cuadro con el nombre de la posible enfermedad y su nivel de certeza
            if possible_label is not None:
                possible_name = CLASS_DISPLAY.get(
                    possible_label, "Otra condición por identificar"
                )
                possible_type = recommendation.get("tipo", "Condición por confirmar")
                possible_score = dict(results).get(possible_label, 0.0)

                if possible_score >= 0.60:
                    certainty_level = "alto"
                elif possible_score >= 0.35:
                    certainty_level = "medio"
                else:
                    certainty_level = "bajo"

                possible_explanation = CLASS_EXPLANATIONS.get(possible_label, "")

                st.markdown(
                    f"""
                    <div class="diagnostico-box">
                      <h3>🔎 Posible enfermedad: {html.escape(possible_name)}</h3>
                      <p><strong>Tipo de condición:</strong> {html.escape(str(possible_type))}</p>
                      <p><strong>Nivel de certeza de esta sospecha:</strong>
                         {certainty_level} ({possible_score * 100:.2f} %)</p>
                      <p>{html.escape(possible_explanation)}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if certainty_level == "bajo":
                    st.caption(
                        "Esta sospecha tiene certeza baja: el modelo estaba más "
                        "inclinado hacia otras categorías. Tómala solo como una "
                        "pista para revisar el cultivo y confirma los síntomas en campo."
                    )

            # Primero se muestran las puntuaciones, de mayor a menor.
            st.markdown("### 📊 Resumen del análisis")
            for label, score in results[:3]:
                translated = CLASS_DISPLAY.get(
                    label, "Otra condición por identificar"
                )
                st.write(f"**{translated}: {score * 100:.2f} %**")
                st.progress(min(max(score, 0.0), 1.0))

            st.caption(
                "Estos porcentajes son puntuaciones del modelo para comparar sus "
                "categorías; no representan una probabilidad clínica ni garantizan "
                "que la enfermedad esté presente."
            )

            # Aviso breve después del título y los porcentajes, sin interrumpirlos.
            if (
                decision["status"] == "uncertain"
                or low_confidence
                or ambiguous_healthy
            ):
                st.warning(
                    "La evaluación no encontró evidencia suficiente para señalar "
                    "una sola enfermedad. Revisa la hoja y toma otra fotografía "
                    "con buena luz y enfoque antes de decidir un tratamiento."
                )
            elif decision["status"] == "secondary_candidate":
                st.info(
                    "La evaluación secundaria encontró una enfermedad específica "
                    "con una puntuación destacada frente a las demás categorías. "
                    "Tómala como una sospecha orientativa y confirma los síntomas en campo."
                )
            elif predicted_label == "Healthy":
                st.success(
                    "🌿 El modelo se inclina por una hoja sana; esto no descarta "
                    "manchas pequeñas ni deficiencias nutricionales."
                )
            else:
                st.info(
                    "Esta es una identificación orientativa. Revisa otras hojas y "
                    "confirma el problema en el cultivo antes de aplicar tratamientos."
                )

            if decision["status"] == "secondary_candidate":
                st.caption(
                    "La categoría principal original fue «Posibles síntomas de varias "
                    "enfermedades». La segunda evaluación priorizó la señal específica "
                    f"«{CLASS_DISPLAY.get(predicted_label, predicted_label)}». "
                    "Esta priorización es una regla auxiliar y debe validarse con "
                    "fotografías de campo confirmadas por un especialista."
                )

            if decision["status"] == "uncertain":
                # NUEVO: el texto ahora aclara que se muestra una sospecha orientativa
                st.info(
                    "Las puntuaciones de las posibles causas no se separan lo "
                    "suficiente como para confirmar una enfermedad. Por eso se "
                    "muestra, solo como sospecha orientativa, la categoría de "
                    "enfermedad con mayor puntuación."
                )

            # NUEVO: estas notas ahora usan la posible enfermedad mostrada
            if possible_label == "YLD":
                st.info(
                    "YLD es una etiqueta del conjunto de entrenamiento cuyo "
                    "significado no está confirmado. Por eso no se muestra como "
                    "una enfermedad específica."
                )

            if possible_label == "Rust / Leaf Spot":
                st.info(
                    "La categoría incluye roya y manchas foliares. No permite confirmar "
                    "por sí sola que se trate de mancha algácea causada por "
                    "Cephaleuros virescens."
                )

            if possible_label == "Tea Mosquito Bug / Thrips":
                st.info(
                    "El modelo agrupa señales asociadas a trips y chinche del té; "
                    "no distingue con certeza cuál insecto causó el daño."
                )

            with st.expander("🌿 Otros signos que conviene observar en tu guayabo"):
                st.write(
                    "Además del resultado principal, revisa la coloración, la textura "
                    "y la forma de las hojas. Estos cambios pueden dar pistas importantes "
                    "sobre el estado de la planta:"
                )
                st.markdown(
                    "- **Posible deficiencia de hierro:** observa si las hojas jóvenes "
                    "presentan amarillamiento, especialmente entre las venas."
                )
                st.markdown(
                    "- **Posible deficiencia de fósforo:** presta atención a manchas "
                    "o tonalidades rojizas en los bordes de las hojas."
                )
                st.markdown(
                    "- **Posible daño por gusano enrollador:** revisa si hay hojas "
                    "enrolladas, perforadas o con partes comidas."
                )
                st.markdown(
                    "- **Posibles daños por trips:** observa pequeñas lesiones, "
                    "manchas o zonas decoloradas en la superficie de las hojas."
                )
                st.caption(
                    "Estas observaciones son señales para revisar con mayor atención; "
                    "por sí solas no confirman una causa específica."
                )

            # La sección de recomendaciones aparece inmediatamente después del resumen.
            st.markdown(
                '<h3 class="nature-header">📋 ¿Qué puedes hacer para cuidar tu guayabo?</h3>',
                unsafe_allow_html=True,
            )
            # Recomendaciones específicas según la posible enfermedad mostrada.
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

            # La recolección de opiniones se habilitará cuando exista un destino
            # persistente (por ejemplo, una tabla de base de datos o una hoja).
            # No se muestra un botón que sugiera enviar datos cuando no se guardan.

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
