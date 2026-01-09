"""
Script de utilidad para mover modelos de la raíz a la carpeta models/.
"""
import sys
from pathlib import Path

# Añadir el directorio raíz al path
sys.path.insert(0, str(Path(__file__).parent.parent))

import shutil
import config


def move_models_to_models_dir():
    """Mueve los modelos de la raíz a la carpeta models/ si existen."""
    models_to_move = [
        "modelo_tomates_resnet50.h5",
        "modelo_tomates_efficientnetb0.h5",
        "modelo_tomates_densenet121.h5"
    ]
    
    moved = 0
    for model_file in models_to_move:
        source = config.BASE_DIR / model_file
        dest = config.MODELS_DIR / model_file
        
        if source.exists() and not dest.exists():
            print(f"Moviendo {model_file}...")
            shutil.move(str(source), str(dest))
            print(f"[OK] {model_file} movido a {config.MODELS_DIR}")
            moved += 1
            
            # También mover metadata si existe
            metadata_source = config.BASE_DIR / f"{Path(model_file).stem}_metadata.json"
            metadata_dest = config.MODELS_DIR / f"{Path(model_file).stem}_metadata.json"
            if metadata_source.exists():
                shutil.move(str(metadata_source), str(metadata_dest))
                print(f"[OK] Metadata de {model_file} movida")
        elif dest.exists():
            print(f"[OK] {model_file} ya está en {config.MODELS_DIR}")
        elif not source.exists():
            print(f"[WARNING] {model_file} no encontrado en la raíz")
    
    if moved == 0:
        print("\nNo hay modelos para mover. Todos están en su lugar correcto.")
    else:
        print(f"\n[OK] {moved} modelo(s) movido(s) correctamente.")


if __name__ == "__main__":
    print("Moviendo modelos a la carpeta models/...")
    move_models_to_models_dir()

