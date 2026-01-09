"""
Utilidades para cálculo y visualización de métricas de modelos.
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    accuracy_score,
    top_k_accuracy_score
)
from typing import Dict, List, Tuple, Any
import config


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    top_k: int = 2
) -> Dict[str, Any]:
    """
    Calcula métricas completas para clasificación multiclase.
    
    Args:
        y_true: Etiquetas verdaderas
        y_pred: Predicciones del modelo
        class_names: Nombres de las clases
        top_k: K para top-k accuracy
        
    Returns:
        Diccionario con todas las métricas calculadas
    """
    # Accuracy estándar
    accuracy = accuracy_score(y_true, y_pred)
    
    # Top-K accuracy
    # Necesitamos las probabilidades para top-k, así que esto se calcula por separado
    # si se proporcionan las probabilidades
    
    # Precision, Recall, F1 por clase
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    
    # Métricas macro y weighted
    precision_macro = np.mean(precision)
    recall_macro = np.mean(recall)
    f1_macro = np.mean(f1)
    
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    
    # Matriz de confusión
    cm = confusion_matrix(y_true, y_pred)
    
    # Métricas por clase
    class_metrics = {}
    for i, class_name in enumerate(class_names):
        class_metrics[class_name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1_score": float(f1[i]),
            "support": int(support[i])
        }
    
    metrics = {
        "accuracy": float(accuracy),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "confusion_matrix": cm.tolist(),
        "class_metrics": class_metrics,
        "classification_report": classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True
        )
    }
    
    return metrics


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str = "Matriz de Confusión",
    save_path: Path = None
) -> None:
    """
    Visualiza la matriz de confusión.
    
    Args:
        cm: Matriz de confusión
        class_names: Nombres de las clases
        title: Título del gráfico
        save_path: Ruta donde guardar el gráfico (opcional)
    """
    plt.figure(figsize=(8, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Cantidad'}
    )
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel('Etiqueta verdadera', fontsize=12)
    plt.xlabel('Etiqueta predicha', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Matriz de confusión guardada en: {save_path}")
    
    plt.show()


def plot_training_history(
    history: Dict[str, List[float]],
    title: str = "Historial de Entrenamiento",
    save_path: Path = None
) -> None:
    """
    Visualiza el historial de entrenamiento (accuracy y loss).
    
    Args:
        history: Historial del entrenamiento (dict con 'accuracy', 'val_accuracy', 'loss', 'val_loss')
        title: Título del gráfico
        save_path: Ruta donde guardar el gráfico (opcional)
    """
    epochs = range(1, len(history.get('accuracy', [])) + 1)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy
    if 'accuracy' in history and 'val_accuracy' in history:
        axes[0].plot(epochs, history['accuracy'], 'b-o', label='Entrenamiento', linewidth=2)
        axes[0].plot(epochs, history['val_accuracy'], 'r-s', label='Validación', linewidth=2)
        axes[0].set_title('Accuracy', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Épocas')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        axes[0].set_ylim([0, 1])
    
    # Loss
    if 'loss' in history and 'val_loss' in history:
        axes[1].plot(epochs, history['loss'], 'b-o', label='Entrenamiento', linewidth=2)
        axes[1].plot(epochs, history['val_loss'], 'r-s', label='Validación', linewidth=2)
        axes[1].set_title('Loss', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Épocas')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Historial de entrenamiento guardado en: {save_path}")
    
    plt.show()


def save_metrics_report(
    metrics: Dict[str, Any],
    model_name: str,
    save_dir: Path = None
) -> Path:
    """
    Guarda el reporte de métricas en formato JSON.
    
    Args:
        metrics: Diccionario con las métricas calculadas
        model_name: Nombre del modelo
        save_dir: Directorio donde guardar (por defecto: config.RESULTS_DIR)
        
    Returns:
        Ruta del archivo guardado
    """
    if save_dir is None:
        save_dir = config.RESULTS_DIR
    
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Crear reporte simplificado para guardar
    report = {
        "model_name": model_name,
        "overall_metrics": {
            "accuracy": metrics["accuracy"],
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
            "f1_macro": metrics["f1_macro"],
            "precision_weighted": metrics["precision_weighted"],
            "recall_weighted": metrics["recall_weighted"],
            "f1_weighted": metrics["f1_weighted"]
        },
        "class_metrics": metrics["class_metrics"],
        "confusion_matrix": metrics["confusion_matrix"]
    }
    
    save_path = save_dir / f"metrics_{model_name.lower()}.json"
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"[OK] Reporte de métricas guardado en: {save_path}")
    
    return save_path

