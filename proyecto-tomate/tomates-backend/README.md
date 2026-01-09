# 🍅 Backend - API de Detección de Tomates

API REST desarrollada con Flask para la clasificación y segmentación de tomates usando modelos de deep learning.

## 📋 Características

- **Clasificación de Estados**: DenseNet121 para identificar 4 estados de tomates
- **Segmentación**: YOLOv8 para detección y segmentación con polígonos
- **Almacenamiento**: MongoDB para guardar historial de predicciones
- **Lazy Loading**: Carga eficiente de modelos pesados
- **CORS**: Configurado para comunicación con frontend
- **Health Checks**: Endpoints para monitoreo

## 🚀 Inicio Rápido

### Instalación

```bash
# Crear entorno virtual
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Instalar dependencias
pip install -r requirements.txt

# Configurar variables de entorno
cp .env.example .env
# Editar .env con tus credenciales de MongoDB
```

### Ejecución

```bash
python app.py
```

El servidor estará disponible en `http://localhost:5000`

## 📁 Estructura

```
tomates-backend/
├── app.py                    # Aplicación Flask principal
├── requirements.txt          # Dependencias Python
├── runtime.txt              # Versión de Python (3.11)
├── startup.sh               # Script de inicio para Azure
├── .env.example             # Ejemplo de variables de entorno
└── models/                   # Modelos entrenados
    ├── modelo_tomates_densenet121.weights.h5
    └── best_seg.pt
```

## 🔌 API Endpoints

### `GET /`
Verifica el estado del servidor.

**Respuesta:**
```json
{
  "status": "ok",
  "message": "Tomates API funcionando"
}
```

### `GET /health`
Health check endpoint (no requiere inicialización de BD).

**Respuesta:**
```json
{
  "status": "ok"
}
```

### `POST /predict_class/<model_name>`
Clasifica una imagen de tomate.

**Parámetros:**
- `model_name`: `densenet` (único modelo disponible)
- `image`: Archivo de imagen (multipart/form-data, requerido)
- `source`: `upload` o `camera` (opcional, por defecto: `upload`)

**Ejemplo con cURL:**
```bash
curl -X POST http://localhost:5000/predict_class/densenet \
  -F "image=@tomate.jpg" \
  -F "source=upload"
```

**Respuesta exitosa (200):**
```json
{
  "model": "densenet",
  "label": "Ripe",
  "label_index": 2,
  "confidence": 0.967,
  "probs": [0.01, 0.02, 0.967, 0.003]
}
```

**Clases disponibles:**
- `Damaged` (Dañado) - índice 0
- `Old` (Viejo) - índice 1
- `Ripe` (Maduro) - índice 2
- `Unripe` (Verde) - índice 3

**Errores:**
- `400`: Falta el archivo 'image' o modelo no encontrado
- `500`: Error durante la predicción

### `POST /segment`
Segmenta tomates en una imagen usando YOLOv8.

**Parámetros:**
- `image`: Archivo de imagen (multipart/form-data, requerido)
- `source`: `upload` o `camera` (opcional, por defecto: `upload`)

**Ejemplo con cURL:**
```bash
curl -X POST http://localhost:5000/segment \
  -F "image=@tomate.jpg" \
  -F "source=upload"
```

**Respuesta exitosa (200):**
```json
{
  "masked_image": "iVBORw0KGgoAAAANSUhEUgAA..."
}
```

La imagen está codificada en base64 y puede ser decodificada directamente.

**Errores:**
- `400`: Falta el archivo 'image'
- `500`: Modelo de segmentación no disponible o error durante la segmentación

### `GET /history`
Obtiene las últimas 20 predicciones guardadas en MongoDB.

**Respuesta:**
```json
[
  {
    "timestamp": "2024-01-15T10:30:00.000Z",
    "model_name": "densenet",
    "source": "upload",
    "label": "Ripe",
    "probs": ["0.01", "0.02", "0.967", "0.003"],
    "confidence": 0.967,
    "type": "classification"
  },
  ...
]
```

### `GET /recent`
Obtiene las últimas 10 predicciones con imágenes para la galería.

**Respuesta:**
```json
[
  {
    "id": "65a1b2c3d4e5f6g7h8i9j0k1",
    "timestamp": "2024-01-15T10:30:00.000Z",
    "model_name": "densenet",
    "source": "camera",
    "label": "Ripe",
    "type": "classification",
    "confidence": 0.967,
    "result_image": "base64_encoded_image",
    "original_image": "base64_encoded_image",
    "detections": null
  },
  ...
]
```

## ⚙️ Configuración

### Variables de Entorno

Crear archivo `.env` basado en `.env.example`:

```env
MONGODB_URI=mongodb://localhost:27017/
MONGODB_DB_NAME=tomates_db
PORT=5000
```

### Modelos Requeridos

El backend requiere los siguientes modelos en `models/`:

1. **DenseNet121**: `modelo_tomates_densenet121.weights.h5`
   - Archivo de pesos del modelo de clasificación
   - Tamaño aproximado: ~30 MB

2. **YOLOv8-seg**: `best_seg.pt`
   - Modelo de segmentación
   - Tamaño aproximado: ~50 MB

## 🏗️ Arquitectura

### Lazy Loading de Modelos

Los modelos se cargan solo cuando se necesitan para optimizar el tiempo de inicio:

```python
# El modelo se carga en la primera petición
model = get_densenet_model()  # Carga lazy
```

### Conexión a MongoDB

La conexión a MongoDB se inicializa de forma lazy y se reutiliza:

```python
collection = get_predictions_collection()  # Conexión lazy
```

### Almacenamiento de Predicciones

Cada predicción se guarda en MongoDB con:
- Timestamp
- Modelo usado
- Fuente (upload/camera)
- Resultado (label, probabilidades)
- Imágenes (original y resultado) en base64

## 🔧 Desarrollo

### Estructura del Código

- **Configuración**: Variables de entorno y constantes
- **Modelos**: Funciones de carga lazy de TensorFlow y YOLO
- **MongoDB**: Funciones de conexión y almacenamiento
- **Endpoints**: Rutas Flask para la API
- **Helpers**: Preprocesamiento de imágenes y utilidades

## 📦 Dependencias Principales

- `flask>=3.0.0`: Framework web
- `tensorflow==2.15.0`: Deep learning
- `ultralytics`: YOLOv8
- `pymongo>=4.5.0`: Cliente MongoDB
- `pillow==10.4.0`: Procesamiento de imágenes
- `python-dotenv>=1.0.0`: Variables de entorno

Ver `requirements.txt` para lista completa.

## 🚀 Despliegue

### Azure App Service

El proyecto incluye `startup.sh` para despliegue en Azure:

```bash
# El script detecta automáticamente la ubicación de app.py
# Instala dependencias del sistema (OpenCV)
# Inicia la aplicación Flask
```

### Variables de Entorno en Producción

Configurar en Azure Portal → Configuration → Application Settings:
- `MONGODB_URI`
- `MONGODB_DB_NAME`
- `PORT` (opcional)

## 📝 Notas

- Los modelos se cargan en memoria al primer uso
- Las imágenes se procesan en memoria (no se guardan en disco)
- MongoDB debe estar accesible antes de usar endpoints que lo requieren
- El endpoint `/health` no requiere MongoDB
