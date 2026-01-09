"""
Configuración centralizada del proyecto de detección de tomates.
"""
import os
from pathlib import Path

# Directorio base del proyecto
BASE_DIR = Path(__file__).parent.resolve()

# Rutas del dataset (ajustar según estructura real)
DATASET_DIR = BASE_DIR / "dataset" / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"

# Si la estructura es diferente, descomentar y ajustar:
# DATASET_DIR = BASE_DIR / "dataset"
# TRAIN_DIR = DATASET_DIR / "train"
# VAL_DIR = DATASET_DIR / "val"

# Configuración de imágenes
IMG_SIZE = (180, 180)
BATCH_SIZE = 32
NUM_CLASSES = 4
CLASS_NAMES = ["Damaged", "Old", "Ripe", "Unripe"]

# Configuración de modelos
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Rutas de los modelos (todos en models/)
MODEL_PATHS = {
    "ResNet50": MODELS_DIR / "modelo_tomates_resnet50",
    "EfficientNetB0": MODELS_DIR / "modelo_tomates_efficientnetb0",
    "DenseNet121": MODELS_DIR / "modelo_tomates_densenet121"
}

# Modelo seleccionado (el mejor según la comparación)
BEST_MODEL_NAME = "DenseNet121"

# Ruta del mejor modelo (usa MODEL_PATHS para consistencia)
BEST_MODEL_PATH = MODEL_PATHS[BEST_MODEL_NAME]

# Configuración de entrenamiento
EPOCHS = 10
LEARNING_RATE = 5e-4
DROPOUT_RATE = 0.3

# Configuración de aumento de datos
AUGMENTATION_CONFIG = {
    "rotation_range": 20,
    "width_shift_range": 0.1,
    "height_shift_range": 0.1,
    "horizontal_flip": True,
    "rescale": 1.0 / 255.0
}

# Configuración de validación
VAL_CONFIG = {
    "rescale": 1.0 / 255.0
}

# Rutas de logs y resultados
LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(exist_ok=True)

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Configuración de la API
API_HOST = "0.0.0.0"
API_PORT = 5000
API_DEBUG = False

# Validar que las rutas existan
def validate_paths():
    """Valida que las rutas necesarias existan."""
    if not TRAIN_DIR.exists():
        raise FileNotFoundError(f"Directorio de entrenamiento no encontrado: {TRAIN_DIR}")
    if not VAL_DIR.exists():
        raise FileNotFoundError(f"Directorio de validación no encontrado: {VAL_DIR}")
    
    print(f"[OK] Directorio de entrenamiento: {TRAIN_DIR}")
    print(f"[OK] Directorio de validación: {VAL_DIR}")

