# 🍅 Sistema de Detección y Clasificación de Tomates

Sistema completo de visión por computador para la detección, clasificación y segmentación de tomates según su estado de madurez. Este proyecto implementa modelos de deep learning entrenados con TensorFlow y YOLOv8 para análisis de imágenes en tiempo real.

## 📋 Tabla de Contenidos

- [Características](#-características)
- [Arquitectura del Proyecto](#-arquitectura-del-proyecto)
- [Tecnologías Utilizadas](#-tecnologías-utilizadas)
- [Modelos Entrenados](#-modelos-entrenados)
- [Instalación](#-instalación)
- [Configuración](#-configuración)
- [Uso](#-uso)
- [Estructura del Proyecto](#-estructura-del-proyecto)
- [API del Backend](#-api-del-backend)
- [Resultados](#-resultados)

## ✨ Características

- **Clasificación de Estados**: Identifica 4 estados de tomates (Dañado, Viejo, Maduro, Verde) con alta precisión
- **Segmentación con YOLOv8**: Detección y segmentación de tomates con polígonos precisos
- **Interfaz Web Moderna**: Frontend React con soporte para cámara web y carga de imágenes
- **API RESTful**: Backend Flask con endpoints documentados
- **Almacenamiento en MongoDB**: Historial de predicciones con imágenes
- **Múltiples Modelos**: Comparación entre DenseNet121, ResNet50 y EfficientNetB0
- **Seguridad**: Variables de entorno para configuración sensible

## 🏗️ Arquitectura del Proyecto

```
Proyecto-deteccion-de-tomates/
├── proyecto-tomate/
│   ├── tomates-backend/      # API Flask + Modelos
│   └── tomates-frontend/      # Interfaz React
├── modelado_datos/            # Scripts de entrenamiento
└── backup_models/             # Modelos de respaldo
```

### Flujo de Trabajo

1. **Entrenamiento**: Scripts en `modelado_datos/` para entrenar y comparar modelos
2. **Inferencia**: Backend Flask carga modelos entrenados para predicciones
3. **Interfaz**: Frontend React permite subir imágenes o usar cámara web
4. **Almacenamiento**: MongoDB guarda todas las predicciones con metadatos

## 🛠️ Tecnologías Utilizadas

### Backend
- **Python 3.11**
- **Flask 3.x**: Framework web para la API
- **TensorFlow 2.15.0**: Deep learning para clasificación
- **YOLOv8 (Ultralytics)**: Segmentación con detección de objetos
- **MongoDB (PyMongo)**: Base de datos NoSQL
- **Pillow**: Procesamiento de imágenes
- **NumPy**: Operaciones numéricas

### Frontend
- **React 19**: Framework UI
- **Vite**: Build tool y dev server
- **Axios**: Cliente HTTP
- **React Webcam**: Captura de imágenes desde cámara

### Entrenamiento
- **TensorFlow/Keras**: Entrenamiento de modelos
- **Data Augmentation**: Aumento de datos para mejor generalización
- **Early Stopping**: Prevención de overfitting
- **Transfer Learning**: Fine-tuning de modelos pre-entrenados

## 🤖 Modelos Entrenados

### DenseNet121 (Modelo Principal)
- **Precisión**: 92.68%
- **F1-Score (macro)**: 91.25%
- **Clases**: Damaged, Old, Ripe, Unripe
- **Tamaño de entrada**: 180x180 píxeles
- **Arquitectura**: Transfer learning con fine-tuning

### YOLOv8-seg (Segmentación)
- **Tipo**: Modelo de segmentación con detección
- **Salida**: Máscaras de segmentación con polígonos
- **Uso**: Detección precisa de tomates en imágenes

### Modelos Comparados
- **ResNet50**: Evaluado durante el entrenamiento
- **EfficientNetB0**: Evaluado durante el entrenamiento
- **Selección**: DenseNet121 elegido por mejor balance precisión/rendimiento

## 📦 Instalación

### Prerrequisitos

- Python 3.11
- Node.js 18+ y npm
- MongoDB (local o remoto)
- Git

### Backend

```bash
cd proyecto-tomate/tomates-backend

# Crear entorno virtual
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate

# Instalar dependencias
pip install -r requirements.txt

# Configurar variables de entorno (ver ENV_EXAMPLE.txt)
# Copiar ENV_EXAMPLE.txt a .env y editar con tus credenciales
# En Windows: copy ENV_EXAMPLE.txt .env
# En Linux/Mac: cp ENV_EXAMPLE.txt .env
```

### Frontend

```bash
cd proyecto-tomate/tomates-frontend

# Instalar dependencias
npm install

# Configurar variable de entorno
# Crear archivo .env.local con:
# VITE_API_URL=http://localhost:5000
```

## ⚙️ Configuración

### Variables de Entorno

Crea un archivo `.env` en `tomates-backend/` con:

```env
# MongoDB
MONGODB_URI=mongodb://localhost:27017/
MONGODB_DB_NAME=tomates_db

# Servidor
PORT=5000
```

### Modelos

Asegúrate de tener los modelos entrenados en:
- `tomates-backend/models/modelo_tomates_densenet121.weights.h5`
- `tomates-backend/models/best_seg.pt`

## 🚀 Uso

### Iniciar Backend

```bash
cd proyecto-tomate/tomates-backend
python app.py
```

El servidor estará disponible en `http://localhost:5000`

### Iniciar Frontend

```bash
cd proyecto-tomate/tomates-frontend
npm run dev
```

La aplicación estará disponible en `http://localhost:5173`

### Entrenar Modelos (Opcional)

```bash
cd modelado_datos

# Entrenar DenseNet121
python train/train_densenet121.py

# Comparar modelos
python train/compare_models.py
```

## 📁 Estructura del Proyecto

```
Proyecto-deteccion-de-tomates/
├── README.md                          # Este archivo
├── .gitignore                         # Archivos ignorados por Git
│
├── proyecto-tomate/
│   ├── tomates-backend/
│   │   ├── app.py                     # API Flask principal
│   │   ├── requirements.txt            # Dependencias Python
│   │   ├── runtime.txt                 # Versión de Python
│   │   ├── startup.sh                  # Script de inicio (Azure)
│   │   ├── .env.example                # Ejemplo de variables de entorno
│   │   ├── README.md                   # Documentación del backend
│   │   └── models/                     # Modelos entrenados
│   │       ├── modelo_tomates_densenet121.weights.h5
│   │       └── best_seg.pt
│   │
│   └── tomates-frontend/
│       ├── src/
│       │   ├── App.jsx                 # Componente principal
│       │   └── App.css                 # Estilos
│       ├── package.json                # Dependencias Node
│       └── README.md                   # Documentación del frontend
│
└── modelado_datos/
    ├── train/                          # Scripts de entrenamiento
    │   ├── train_densenet121.py
    │   ├── train_resnet.py
    │   ├── train_efficienNet.py
    │   └── compare_models.py
    ├── inference/                      # Scripts de inferencia
    ├── utils/                          # Utilidades
    ├── config.py                       # Configuración centralizada
    ├── dataset/                        # Dataset de entrenamiento
    └── results/                        # Resultados y métricas
```

## 🔌 API del Backend

### Endpoints Principales

#### `GET /`
Verifica que el servidor está funcionando.

**Respuesta:**
```json
{
  "status": "ok",
  "message": "Tomates API funcionando"
}
```

#### `POST /predict_class/<model_name>`
Clasifica una imagen de tomate.

**Parámetros:**
- `model_name`: `densenet`
- `image`: Archivo de imagen (multipart/form-data)
- `source`: `upload` o `camera` (opcional)

**Respuesta:**
```json
{
  "model": "densenet",
  "label": "Ripe",
  "label_index": 2,
  "confidence": 0.967,
  "probs": [0.01, 0.02, 0.967, 0.003]
}
```

#### `POST /segment`
Segmenta tomates en una imagen usando YOLOv8.

**Parámetros:**
- `image`: Archivo de imagen (multipart/form-data)
- `source`: `upload` o `camera` (opcional)

**Respuesta:**
```json
{
  "masked_image": "base64_encoded_image_string"
}
```

#### `GET /history`
Obtiene las últimas 20 predicciones guardadas.

#### `GET /recent`
Obtiene las últimas 10 predicciones con imágenes para la galería.

#### `GET /health`
Health check endpoint.

Ver [README del backend](proyecto-tomate/tomates-backend/README.md) para documentación completa.

## 🌐 Despliegue

### Azure App Service

El proyecto incluye configuración para Azure:

- `startup.sh`: Script de inicio para contenedores Linux
- `runtime.txt`: Especifica Python 3.11
- `.deployment`: Configuración de despliegue

### Variables de Entorno en Producción

Configurar en Azure Portal:
- `MONGODB_URI`
- `MONGODB_DB_NAME`
- `PORT` (opcional, por defecto 5000)

## 📊 Resultados

### Métricas del Modelo DenseNet121

- **Accuracy**: 92.68%
- **Precision (macro)**: 93.62%
- **Recall (macro)**: 90.02%
- **F1-Score (macro)**: 91.25%

### Métricas por Clase

| Clase | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Damaged | 94.87% | 69.81% | 80.43% | 106 |
| Old | 84.52% | 95.95% | 89.87% | 222 |
| Ripe | 96.77% | 95.45% | 96.11% | 220 |
| Unripe | 98.31% | 98.86% | 98.58% | 176 |

## 📝 Licencia

Este proyecto es de código abierto y está disponible para uso educativo y de demostración.

## 👤 Autor

Proyecto desarrollado como demostración de habilidades en:
- Deep Learning y Computer Vision
- Desarrollo Full Stack (Python/Flask + React)
- APIs RESTful
- Integración de modelos de ML en producción