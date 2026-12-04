**Universidad Nacional Autónoma de Honduras (UNAH)**

# 🌿 Bio-Diagnóstico Fitosanitario: Monitoreo Agrícola Inteligente para Guayaba

Proyecto final de Inteligencia Artificial, hecho con fines educativos.

Aplicación web que analiza una foto de una hoja de guayaba y, usando inteligencia artificial, identifica si está sana o si tiene alguna enfermedad o plaga. Además, muestra recomendaciones de manejo agrícola en lenguaje sencillo.

---

## 👥 Integrantes

| Nombre completo | Número de cuenta |
|---|---|
| Vianey Amirany Diaz Morales | 20211900020 |
| Antonio [ESCRIBIR APELLIDOS] | [ESCRIBIR NÚMERO DE CUENTA] |

---

## 🔗 Enlaces del proyecto

- **Aplicación en línea (Streamlit):** [PEGAR AQUÍ EL LINK DE STREAMLIT]
- **Repositorio en GitHub:** [PEGAR AQUÍ EL LINK DE GITHUB]

---

## 📊 Bases de datos utilizadas

Las imágenes con las que se entrenó el modelo provienen de las siguientes bases de datos:

1. [PEGAR AQUÍ LA URL O LINK DE LA BASE DE DATOS 1]
2. [PEGAR AQUÍ LA URL O LINK DE LA BASE DE DATOS 2 (si aplica)]

*(Sección a completar por Antonio.)*

---

## 🎯 ¿Qué hace la aplicación?

1. El usuario sube una foto de una hoja de guayaba, o toma una con la cámara.
2. La aplicación separa la hoja del fondo de la imagen.
3. Extrae características de la hoja: colores y textura.
4. Un modelo de inteligencia artificial clasifica el estado de la hoja.
5. Se muestra el diagnóstico con sus recomendaciones: práctica cultural, alternativa ecológica y control químico responsable.

### Condiciones que puede reconocer

- Hoja sana
- Antracnosis
- Roya roja (mancha algal, causada por *Cephaleuros virescens*)
- Daño por oruga
- Mosca blanca en espiral

---

## 🧠 ¿Cómo funciona? (explicado de forma sencilla)

- **Segmentación (GrabCut):** quita el fondo de la foto para que el modelo se fije solo en la hoja.
- **Características de color:** promedio y variación de los colores en los espacios RGB y HSV.
- **Características de textura:** se calcula la matriz GLCM, que mide qué tan lisa o rugosa se ve la hoja.
- **Clasificador SVM:** modelo de aprendizaje automático (Máquina de Vectores de Soporte) que decide a cuál condición se parece más la hoja.
- **Escalador:** ajusta los valores de las características para que el modelo los interprete correctamente.

En total, el modelo analiza 18 características por cada imagen, reducida a 128x128 píxeles.

---

## 🛠️ Tecnologías utilizadas

- Python
- Streamlit (interfaz web)
- OpenCV (procesamiento de imágenes y segmentación)
- scikit-image (textura GLCM)
- scikit-learn (modelo SVM y escalador)
- joblib (guardar y cargar el modelo)
- Pillow y NumPy

---

## 📁 Archivos del repositorio

- `app.py`: código principal de la aplicación.
- `modelo_svm.pkl`: modelo de inteligencia artificial ya entrenado.
- `scaler.pkl`: escalador de las características.
- `recomendaciones.json`: textos de diagnóstico y recomendaciones por enfermedad.
- `requirements.txt`: lista de librerías necesarias.
- `.streamlit/config.toml`: configuración del tema visual claro.

---

## ▶️ Cómo ejecutarlo en la computadora

1. Instalar las librerías con el comando `pip install -r requirements.txt`
2. Iniciar la aplicación con el comando `streamlit run app.py`
3. Abrir en el navegador la dirección que aparece en la terminal.

---

## ⚠️ Aviso importante

Este es un proyecto de inteligencia artificial hecho con fines educativos. Los resultados son una ayuda orientativa y **no reemplazan el diagnóstico de un profesional**. Antes de aplicar cualquier producto en un cultivo, se recomienda consultar con un ingeniero agrónomo o o un técnico agrícola.
El modelo puede equivocarse, sobre todo si la foto está borrosa, tiene poca luz, o si la hoja tiene más de un problema a la vez.
 un técnico agrícola.

El modelo puede equivocarse, sobre todo si la foto está borrosa, tiene poca luz, o si la hoja tiene más de un problema a la vez.
