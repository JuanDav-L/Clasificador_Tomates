"""
Utilidades para manejo y preprocesamiento de datos.
"""
from pathlib import Path
from typing import Tuple, List, Dict
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import config


def create_data_generators(
    train_dir: Path = None,
    val_dir: Path = None,
    img_size: Tuple[int, int] = None,
    batch_size: int = None,
    augmentation_config: dict = None,
    val_config: dict = None
) -> Tuple[ImageDataGenerator, ImageDataGenerator]:
    """
    Crea los generadores de datos para entrenamiento y validación.
    
    Args:
        train_dir: Directorio de entrenamiento
        val_dir: Directorio de validación
        img_size: Tamaño de las imágenes
        batch_size: Tamaño del batch
        augmentation_config: Configuración de aumento de datos
        val_config: Configuración de validación
        
    Returns:
        Tupla (train_generator, val_generator)
    """
    # Usar valores por defecto de config si no se proporcionan
    train_dir = train_dir or config.TRAIN_DIR
    val_dir = val_dir or config.VAL_DIR
    img_size = img_size or config.IMG_SIZE
    batch_size = batch_size or config.BATCH_SIZE
    augmentation_config = augmentation_config or config.AUGMENTATION_CONFIG
    val_config = val_config or config.VAL_CONFIG
    
    # Generador de entrenamiento con aumento de datos
    train_datagen = ImageDataGenerator(**augmentation_config)
    
    train_generator = train_datagen.flow_from_directory(
        str(train_dir),
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )
    
    # Generador de validación (sin aumento de datos)
    val_datagen = ImageDataGenerator(**val_config)
    
    val_generator = val_datagen.flow_from_directory(
        str(val_dir),
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    return train_generator, val_generator


def get_class_names_from_generator(generator: ImageDataGenerator) -> Tuple[List[str], Dict[str, int]]:
    """
    Extrae los nombres de clases y sus índices desde un generador.
    
    Args:
        generator: Generador de datos
        
    Returns:
        Tupla (class_names, class_indices)
    """
    class_indices = generator.class_indices
    idx_to_class = {v: k for k, v in class_indices.items()}
    num_classes = generator.num_classes
    class_names = [idx_to_class[i] for i in range(num_classes)]
    
    return class_names, class_indices

