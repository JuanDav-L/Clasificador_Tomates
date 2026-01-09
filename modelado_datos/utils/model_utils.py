"""
Utilidades para serialización y carga de modelos con metadata.
"""
import json
import pickle
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Tuple
import tensorflow as tf
from dataclasses import dataclass, asdict
import config


@dataclass
class ModelMetadata:
    """Metadata del modelo para serialización."""
    model_name: str
    model_architecture: str
    num_classes: int
    class_names: list
    class_indices: dict
    img_size: tuple
    batch_size: int
    epochs_trained: int
    learning_rate: float
    dropout_rate: float
    training_date: str
    metrics: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> dict:
        """Convierte la metadata a diccionario."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: dict) -> 'ModelMetadata':
        """Crea una instancia de ModelMetadata desde un diccionario."""
        return cls(**data)


def save_model_with_metadata(
    model: tf.keras.Model,
    model_path: Path,
    metadata: ModelMetadata,
    save_format: str = 'tf'
) -> None:
    """
    Guarda el modelo y su metadata.

    Args:
        model: Modelo de Keras a guardar
        model_path: Ruta donde guardar el modelo (directorio si save_format='tf')
        metadata: Metadata del modelo
        save_format: 'tf' (SavedModel) o 'h5'
    """
    # Crear directorio base si no existe
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # Guardar el modelo
    if save_format == 'tf':
        # SavedModel -> model_path es un directorio
        model.save(str(model_path), save_format='tf')
    elif save_format == 'h5':
        # HDF5 -> model_path debe terminar en .h5
        if model_path.suffix != ".h5":
            model_path = model_path.with_suffix(".h5")
        model.save(str(model_path), save_format='h5')
    else:
        raise ValueError(f"Formato no soportado: {save_format}. Use 'tf' o 'h5'")

    # Guardar metadata
    metadata_path = model_path.parent / f"{model_path.stem}_metadata.json"
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata.to_dict(), f, indent=2, ensure_ascii=False)

    print(f"[OK] Modelo guardado en: {model_path}")
    print(f"[OK] Metadata guardada en: {metadata_path}")

def load_model_with_metadata(model_path: Path) -> Tuple[tf.keras.Model, ModelMetadata]:
    """
    Carga el modelo y su metadata.
    
    Args:
        model_path: Ruta del modelo a cargar
        
    Returns:
        Tupla (modelo, metadata)
    """
    if not model_path.exists():
        raise FileNotFoundError(f"Modelo no encontrado: {model_path}")
    
    # Cargar el modelo
    model = tf.keras.models.load_model(str(model_path))
    
    # Cargar metadata
    metadata_path = model_path.parent / f"{model_path.stem}_metadata.json"
    
    if metadata_path.exists():
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata_dict = json.load(f)
        metadata = ModelMetadata.from_dict(metadata_dict)
    else:
        # Si no hay metadata, crear una básica
        print(f"[WARNING] No se encontró metadata en {metadata_path}")
        print("  Creando metadata básica...")
        metadata = ModelMetadata(
            model_name=model_path.stem,
            model_architecture="Unknown",
            num_classes=config.NUM_CLASSES,
            class_names=config.CLASS_NAMES,
            class_indices={name: i for i, name in enumerate(config.CLASS_NAMES)},
            img_size=config.IMG_SIZE,
            batch_size=config.BATCH_SIZE,
            epochs_trained=0,
            learning_rate=config.LEARNING_RATE,
            dropout_rate=config.DROPOUT_RATE,
            training_date=datetime.now().isoformat()
        )
    
    print(f"[OK] Modelo cargado desde: {model_path}")
    
    return model, metadata

