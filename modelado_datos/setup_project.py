"""
Script de configuración inicial del proyecto.
Crea las carpetas necesarias y verifica la estructura.
"""
from pathlib import Path
import config


def setup_project():
    """Configura las carpetas y estructura del proyecto."""
    print("=" * 60)
    print("CONFIGURACIÓN INICIAL DEL PROYECTO")
    print("=" * 60)
    
    # Crear carpetas necesarias
    folders = [
        config.MODELS_DIR,
        config.LOGS_DIR,
        config.RESULTS_DIR
    ]
    
    print("\n[1/3] Creando carpetas necesarias...")
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        print(f"[OK] {folder}")
    
    # Verificar estructura del dataset
    print("\n[2/3] Verificando estructura del dataset...")
    try:
        config.validate_paths()
    except FileNotFoundError as e:
        print(f"[WARNING] {e}")
        print("   Por favor, asegúrate de que el dataset esté en la ubicación correcta.")
        print(f"   Se esperaba: {config.TRAIN_DIR} y {config.VAL_DIR}")
    
    # Verificar modelos existentes
    print("\n[3/3] Verificando modelos existentes...")
    models_found = 0
    for model_name, model_path in config.MODEL_PATHS.items():
        if model_path.exists():
            print(f"[OK] {model_name}: {model_path}")
            models_found += 1
        else:
            print(f"[WARNING] {model_name}: No encontrado")
    
    if models_found == 0:
        print("\n[WARNING] No se encontraron modelos entrenados.")
        print("   Ejecuta train/train_densenet121.py para entrenar el modelo.")
    else:
        print(f"\n[OK] {models_found} modelo(s) encontrado(s).")
    
    print("\n" + "=" * 60)
    print("CONFIGURACIÓN COMPLETADA")
    print("=" * 60)
    print("\nPróximos pasos:")
    print("1. Si tienes modelos en la raíz, ejecuta: python utils/move_models.py")
    print("2. Para entrenar el modelo: python train/train_densenet121.py")
    print("3. Para comparar modelos: python train/compare_models.py")
    print("4. Para usar inferencia: python inference/predict.py --gui")
    print("5. Para iniciar la API: python api/app.py")


if __name__ == "__main__":
    setup_project()

