"""
Script para verificar el orden de clases del modelo entrenado en modelado_datos.
"""
import sys
from pathlib import Path

# Añadir el directorio raíz al path
sys.path.insert(0, str(Path(__file__).parent))

import config
from utils.model_utils import load_model_with_metadata

print("=" * 60)
print("VERIFICACIÓN DEL MODELO EN MODELADO_DATOS")
print("=" * 60)

model_path = config.BEST_MODEL_PATH
print(f"\nModelo a verificar: {model_path}")

if not model_path.exists():
    print(f"[ERROR]: No se encontró el modelo en {model_path}")
    exit(1)

try:
    model, metadata = load_model_with_metadata(model_path)
    
    print("\n[OK] MODELO CARGADO CORRECTAMENTE")
    print(f"\n[INFO] INFORMACIÓN DEL MODELO:")
    print(f"   - Nombre: {metadata.model_name}")
    print(f"   - Arquitectura: {metadata.model_architecture}")
    print(f"   - Tamaño de imagen: {metadata.img_size}")
    print(f"   - Número de clases: {metadata.num_classes}")
    
    print(f"\n[INFO] ORDEN DE CLASES (CRÍTICO):")
    print(f"   {metadata.class_names}")
    print(f"\n   Mapeo de índices:")
    for idx, class_name in enumerate(metadata.class_names):
        print(f"      Índice {idx} -> '{class_name}'")
        
        print(f"\n[INFO] CLASS_INDICES:")
    for class_name, idx in metadata.class_indices.items():
        print(f"   '{class_name}' -> Índice {idx}")
    
    print("\n" + "=" * 60)
    print("ESTA ES LA CONFIGURACIÓN CORRECTA PARA EL BACKEND")
    print("=" * 60)
    print(f"CLASS_NAMES = {metadata.class_names}")
    print(f"IMG_SIZE = {metadata.img_size}")
    
except Exception as e:
    print(f"[ERROR]: Error: {e}")
    import traceback
    traceback.print_exc()

