"""
Utilidades para visualización de predicciones y datos.
"""
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
import config


def visualize_prediction(
    image: np.ndarray,
    prediction: np.ndarray,
    class_names: List[str],
    true_label: Optional[str] = None,
    save_path: Optional[Path] = None
) -> None:
    """
    Visualiza una imagen con su predicción.
    
    Args:
        image: Imagen a visualizar
        prediction: Probabilidades de predicción para cada clase
        class_names: Nombres de las clases
        true_label: Etiqueta verdadera (opcional)
        save_path: Ruta donde guardar la visualización (opcional)
    """
    pred_idx = np.argmax(prediction)
    pred_class = class_names[pred_idx]
    confidence = prediction[pred_idx]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Imagen
    axes[0].imshow(image)
    axes[0].axis('off')
    title = f"Predicción: {pred_class}\nConfianza: {confidence:.2%}"
    if true_label:
        title += f"\nVerdadero: {true_label}"
        if true_label == pred_class:
            title += " [OK]"
        else:
            title += " ✗"
    axes[0].set_title(title, fontsize=12, fontweight='bold')
    
    # Probabilidades
    colors = ['green' if i == pred_idx else 'gray' for i in range(len(class_names))]
    axes[1].barh(class_names, prediction, color=colors)
    axes[1].set_xlabel('Probabilidad')
    axes[1].set_xlim([0, 1])
    axes[1].set_title('Probabilidades por Clase', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='x')
    
    # Añadir valores en las barras
    for i, (name, prob) in enumerate(zip(class_names, prediction)):
        axes[1].text(prob + 0.01, i, f'{prob:.2%}', 
                    va='center', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Visualización guardada en: {save_path}")
    
    plt.show()


def plot_class_distribution(
    class_counts: dict,
    title: str = "Distribución de Clases",
    save_path: Optional[Path] = None
) -> None:
    """
    Visualiza la distribución de clases en el dataset.
    
    Args:
        class_counts: Diccionario con conteos por clase
        title: Título del gráfico
        save_path: Ruta donde guardar el gráfico (opcional)
    """
    classes = list(class_counts.keys())
    counts = list(class_counts.values())
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(classes, counts, color='steelblue', edgecolor='black', linewidth=1.5)
    
    # Añadir valores en las barras
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{count}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Clase', fontsize=12)
    plt.ylabel('Cantidad de Imágenes', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Distribución de clases guardada en: {save_path}")
    
    plt.show()

