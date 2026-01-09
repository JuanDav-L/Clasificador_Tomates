"""
Script de inferencia para predecir la clase de una imagen de tomate.
"""
import sys
from pathlib import Path

# Añadir el directorio raíz al path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from typing import Dict, Tuple, Optional

import config
from utils.model_utils import load_model_with_metadata
from utils.visualization import visualize_prediction


class TomatoPredictor:
    """Clase para realizar predicciones sobre imágenes de tomates."""
    
    def __init__(self, model_path: Path = None):
        """
        Inicializa el predictor cargando el modelo.
        
        Args:
            model_path: Ruta del modelo a cargar (por defecto: modelo mejor)
        """
        if model_path is None:
            model_path = config.BEST_MODEL_PATH
        
        if not model_path.exists():
            raise FileNotFoundError(f"Modelo no encontrado: {model_path}")
        
        self.model, self.metadata = load_model_with_metadata(model_path)
        self.model_path = model_path
        
        print(f"[OK] Modelo cargado: {self.metadata.model_name}")
        print(f"[OK] Clases: {self.metadata.class_names}")
    
    def preprocess_image(self, image_path: Path) -> np.ndarray:
        """
        Preprocesa una imagen para la predicción.
        
        Args:
            image_path: Ruta de la imagen
            
        Returns:
            Array preprocesado listo para el modelo
        """
        if not image_path.exists():
            raise FileNotFoundError(f"Imagen no encontrada: {image_path}")
        
        img = load_img(image_path, target_size=self.metadata.img_size)
        img_array = img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array, img
    
    def predict(self, image_path: Path, return_probs: bool = False) -> Dict:
        """
        Predice la clase de una imagen de tomate.
        
        Args:
            image_path: Ruta de la imagen
            return_probs: Si True, retorna todas las probabilidades
            
        Returns:
            Diccionario con la predicción y metadata
        """
        # Preprocesar imagen
        img_array, original_img = self.preprocess_image(image_path)
        
        # Realizar predicción
        predictions = self.model.predict(img_array, verbose=0)[0]
        
        # Obtener clase predicha
        pred_idx = np.argmax(predictions)
        pred_class = self.metadata.class_names[pred_idx]
        confidence = float(predictions[pred_idx])
        
        result = {
            "predicted_class": pred_class,
            "confidence": confidence,
            "all_probabilities": {self.metadata.class_names[i]: float(pred) 
                                 for i, pred in enumerate(predictions)} if return_probs else None,
            "model_name": self.metadata.model_name,
            "image_path": str(image_path)
        }
        
        return result
    
    def predict_and_visualize(
        self,
        image_path: Path,
        true_label: Optional[str] = None,
        save_path: Optional[Path] = None
    ) -> Dict:
        """
        Predice y visualiza el resultado.
        
        Args:
            image_path: Ruta de la imagen
            true_label: Etiqueta verdadera (opcional, para comparación)
            save_path: Ruta donde guardar la visualización (opcional)
            
        Returns:
            Diccionario con la predicción
        """
        # Preprocesar imagen
        img_array, original_img = self.preprocess_image(image_path)
        
        # Realizar predicción
        predictions = self.model.predict(img_array, verbose=0)[0]
        
        # Obtener resultado
        result = self.predict(image_path, return_probs=True)
        
        # Visualizar
        visualize_prediction(
            original_img,
            predictions,
            self.metadata.class_names,
            true_label=true_label,
            save_path=save_path
        )
        
        return result


def predict_image(image_path: str, model_path: str = None) -> Dict:
    """
    Función de conveniencia para predecir una imagen.
    
    Args:
        image_path: Ruta de la imagen a predecir
        model_path: Ruta del modelo (opcional)
        
    Returns:
        Diccionario con la predicción
    """
    image_path = Path(image_path)
    model_path = Path(model_path) if model_path else None
    
    predictor = TomatoPredictor(model_path)
    result = predictor.predict(image_path, return_probs=True)
    
    return result


def predict_with_gui() -> None:
    """Predice una imagen seleccionada con interfaz gráfica."""
    from tkinter import Tk
    from tkinter.filedialog import askopenfilename
    
    # Seleccionar imagen
    root = Tk()
    root.withdraw()
    
    image_path = askopenfilename(
        title="Selecciona una imagen de tomate",
        filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.jfif")]
    )
    
    if not image_path:
        print("No se seleccionó ninguna imagen.")
        return
    
    # Realizar predicción
    try:
        predictor = TomatoPredictor()
        result = predictor.predict_and_visualize(Path(image_path))
        
        print("\n" + "=" * 60)
        print("RESULTADO DE LA PREDICCIÓN")
        print("=" * 60)
        print(f"Imagen: {image_path}")
        print(f"Modelo: {result['model_name']}")
        print(f"Clase predicha: {result['predicted_class']}")
        print(f"Confianza: {result['confidence']:.2%}")
        print("\nProbabilidades por clase:")
        for class_name, prob in result['all_probabilities'].items():
            print(f"  {class_name}: {prob:.2%}")
        print("=" * 60)
        
    except Exception as e:
        print(f"[ERROR] Error durante la predicción: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Predecir clase de tomate en una imagen')
    parser.add_argument('--image', type=str, help='Ruta de la imagen a predecir')
    parser.add_argument('--model', type=str, help='Ruta del modelo (opcional)')
    parser.add_argument('--gui', action='store_true', help='Usar interfaz gráfica')
    
    args = parser.parse_args()
    
    if args.gui:
        predict_with_gui()
    elif args.image:
        result = predict_image(args.image, args.model)
        print(f"\nPredicción: {result['predicted_class']} (confianza: {result['confidence']:.2%})")
    else:
        print("Usa --image <ruta> para predecir una imagen o --gui para usar la interfaz gráfica.")
        print("Ejemplo: python predict.py --image ruta/imagen.jpg")

