"""
Script para comparar los tres modelos entrenados y determinar el mejor.
"""
import sys
from pathlib import Path

# Añadir el directorio raíz al path
sys.path.insert(0, str(Path(__file__).parent.parent))

import tensorflow as tf
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Backend por defecto sin GUI
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List

import config
from utils.data_utils import create_data_generators, get_class_names_from_generator
from utils.metrics import calculate_metrics, save_metrics_report
from utils.model_utils import load_model_with_metadata


def compare_models() -> None:
    """Compara todos los modelos entrenados y genera reportes."""
    # Usar backend sin GUI para no mostrar gráficos intermedios
    matplotlib.use('Agg')
    
    print("=" * 60)
    print("COMPARACIÓN DE MODELOS")
    print("=" * 60)
    
    # Validar rutas
    config.validate_paths()
    
    # Crear generador de validación
    print("\n[1/5] Preparando datos de validación...")
    _, val_generator = create_data_generators()
    class_names, _ = get_class_names_from_generator(val_generator)
    
    print(f"[OK] Imágenes de validación: {val_generator.samples}")
    
    # Almacenar resultados
    results = {
        "Modelo": [],
        "Accuracy": [],
        "Loss": [],
        "Precision_macro": [],
        "Recall_macro": [],
        "F1_macro": [],
        "Precision_weighted": [],
        "Recall_weighted": [],
        "F1_weighted": []
    }
    
    all_metrics = {}
    confusion_matrices = {}  # Almacenar matrices de confusión para mostrar después
    
    # Evaluar cada modelo (SIN mostrar gráficos todavía)
    print("\n[2/5] Evaluando modelos...")
    for model_name, model_path in config.MODEL_PATHS.items():
        if not model_path.exists():
            print(f"[WARNING] Modelo {model_name} no encontrado en {model_path}")
            continue
        
        print(f"\n--- Evaluando {model_name} ---")
        
        try:
            # Cargar modelo
            model, metadata = load_model_with_metadata(model_path)
            
            # Evaluar
            val_generator.reset()
            val_loss, val_accuracy = model.evaluate(val_generator, verbose=0)
            
            # Predicciones
            val_generator.reset()
            predictions = model.predict(val_generator, verbose=0)
            y_pred = np.argmax(predictions, axis=1)
            y_true = val_generator.classes
            
            # Calcular métricas
            metrics = calculate_metrics(y_true, y_pred, class_names)
            all_metrics[model_name] = metrics
            confusion_matrices[model_name] = np.array(metrics["confusion_matrix"])
            
            # Guardar resultados
            results["Modelo"].append(model_name)
            results["Accuracy"].append(metrics["accuracy"])
            results["Loss"].append(val_loss)
            results["Precision_macro"].append(metrics["precision_macro"])
            results["Recall_macro"].append(metrics["recall_macro"])
            results["F1_macro"].append(metrics["f1_macro"])
            results["Precision_weighted"].append(metrics["precision_weighted"])
            results["Recall_weighted"].append(metrics["recall_weighted"])
            results["F1_weighted"].append(metrics["f1_weighted"])
            
            # Guardar métricas del modelo
            save_metrics_report(metrics, model_name, config.RESULTS_DIR)
            
            # Guardar matriz de confusión (sin mostrar)
            plt.figure(figsize=(8, 7))
            sns.heatmap(
                confusion_matrices[model_name],
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=class_names,
                yticklabels=class_names,
                cbar_kws={'label': 'Cantidad'}
            )
            plt.title(f"Matriz de Confusión - {model_name}", fontsize=14, fontweight='bold')
            plt.ylabel('Etiqueta verdadera', fontsize=12)
            plt.xlabel('Etiqueta predicha', fontsize=12)
            plt.tight_layout()
            plt.savefig(config.RESULTS_DIR / f"confusion_matrix_{model_name.lower()}.png", dpi=300, bbox_inches='tight')
            plt.close()  # Cerrar figura sin mostrar
            
            print(f"[OK] Accuracy: {metrics['accuracy']:.4f}")
            print(f"[OK] F1-score (macro): {metrics['f1_macro']:.4f}")
            
        except Exception as e:
            print(f"[ERROR] Error evaluando {model_name}: {e}")
            import traceback
            traceback.print_exc()
    
    if not results["Modelo"]:
        print("\n[ERROR] No se encontraron modelos para comparar.")
        return
    
    # Cerrar todas las figuras anteriores
    plt.close('all')
    
    # Cambiar a backend interactivo para mostrar gráficos finales
    show_graphs = True
    try:
        matplotlib.use('TkAgg')  # Intentar TkAgg primero (Windows/Mac)
    except:
        try:
            matplotlib.use('Qt5Agg')  # Intentar Qt5Agg (Linux)
        except:
            matplotlib.use('Agg')  # Si falla, usar Agg sin mostrar
            show_graphs = False
            print("[WARNING] No se pudo configurar backend interactivo. Los gráficos se guardarán pero no se mostrarán.")
    
    # Mostrar todas las matrices de confusión juntas
    print("\n[3/5] Generando visualizaciones de matrices de confusión...")
    num_models = len(results["Modelo"])
    
    fig_confusion, axes_confusion = plt.subplots(1, num_models, figsize=(6*num_models, 6))
    
    if num_models == 1:
        axes_confusion = [axes_confusion]
    
    for idx, model_name in enumerate(results["Modelo"]):
        sns.heatmap(
            confusion_matrices[model_name],
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            cbar_kws={'label': 'Cantidad'},
            ax=axes_confusion[idx]
        )
        axes_confusion[idx].set_title(f"{model_name}", fontsize=14, fontweight='bold')
        axes_confusion[idx].set_ylabel('Verdadera', fontsize=12)
        axes_confusion[idx].set_xlabel('Predicha', fontsize=12)
    
    plt.suptitle('Matrices de Confusión - Comparación de Modelos', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    confusion_comparison_path = config.RESULTS_DIR / "confusion_matrices_comparison.png"
    plt.savefig(confusion_comparison_path, dpi=300, bbox_inches='tight')
    print(f"[OK] Matrices de confusión guardadas en: {confusion_comparison_path}")
    # Guardar referencia a la figura sin mostrar todavía
    fig_confusion_number = fig_confusion.number
    
    # Generar gráficos comparativos
    print("\n[4/5] Generando gráficos comparativos...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    models = results["Modelo"]
    x = np.arange(len(models))
    
    # Accuracy
    axes[0, 0].bar(models, results["Accuracy"], color='steelblue', edgecolor='black')
    axes[0, 0].set_title('Accuracy', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].set_ylim([0, 1])
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    for i, acc in enumerate(results["Accuracy"]):
        axes[0, 0].text(i, acc + 0.02, f'{acc:.3f}', ha='center', fontweight='bold')
    
    # Loss
    axes[0, 1].bar(models, results["Loss"], color='coral', edgecolor='black')
    axes[0, 1].set_title('Loss', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    for i, loss in enumerate(results["Loss"]):
        axes[0, 1].text(i, loss + max(results["Loss"])*0.02, f'{loss:.3f}', ha='center', fontweight='bold')
    
    # F1-score (macro)
    axes[1, 0].bar(models, results["F1_macro"], color='lightgreen', edgecolor='black')
    axes[1, 0].set_title('F1-Score (Macro)', fontsize=14, fontweight='bold')
    axes[1, 0].set_ylabel('F1-Score')
    axes[1, 0].set_ylim([0, 1])
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    for i, f1 in enumerate(results["F1_macro"]):
        axes[1, 0].text(i, f1 + 0.02, f'{f1:.3f}', ha='center', fontweight='bold')
    
    # F1-score (weighted)
    axes[1, 1].bar(models, results["F1_weighted"], color='gold', edgecolor='black')
    axes[1, 1].set_title('F1-Score (Weighted)', fontsize=14, fontweight='bold')
    axes[1, 1].set_ylabel('F1-Score')
    axes[1, 1].set_ylim([0, 1])
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    for i, f1 in enumerate(results["F1_weighted"]):
        axes[1, 1].text(i, f1 + 0.02, f'{f1:.3f}', ha='center', fontweight='bold')
    
    plt.suptitle('Comparación de Modelos', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    comparison_path = config.RESULTS_DIR / "model_comparison.png"
    plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
    print(f"[OK] Gráfico comparativo guardado en: {comparison_path}")
    # Guardar referencia a la figura sin mostrar todavía
    fig_comparison_number = fig.number
    
    # Determinar mejor modelo
    print("\n[5/5] Determinando mejor modelo...")
    best_idx = np.argmax(results["Accuracy"])
    best_model = results["Modelo"][best_idx]
    
    # Mostrar tabla comparativa
    print("\n" + "=" * 60)
    print("TABLA COMPARATIVA")
    print("=" * 60)
    print(f"{'Modelo':<20} {'Accuracy':<10} {'Loss':<10} {'F1 (Macro)':<12} {'F1 (Weighted)':<15}")
    print("-" * 60)
    for i in range(len(results["Modelo"])):
        marker = " [BEST]" if i == best_idx else ""
        print(f"{results['Modelo'][i]:<20} "
              f"{results['Accuracy'][i]:<10.4f} "
              f"{results['Loss'][i]:<10.4f} "
              f"{results['F1_macro'][i]:<12.4f} "
              f"{results['F1_weighted'][i]:<15.4f}{marker}")
    
    print("\n" + "=" * 60)
    print("RESULTADO FINAL")
    print("=" * 60)
    print(f"Mejor modelo: {best_model}")
    print(f"   Accuracy: {results['Accuracy'][best_idx]:.4f}")
    print(f"   F1-Score (macro): {results['F1_macro'][best_idx]:.4f}")
    print(f"   F1-Score (weighted): {results['F1_weighted'][best_idx]:.4f}")
    print("=" * 60)
    
    # Mostrar todos los gráficos al final
    if show_graphs:
        print("\n[INFO] Mostrando gráficos...")
        print("   (Se abrirán 2 ventanas: Matrices de Confusión y Comparación de Métricas)")
        print("   (Cierra todas las ventanas para continuar)")
        try:
            # Mostrar ambas figuras
            plt.figure(fig_confusion_number)
            plt.show(block=False)
            plt.figure(fig_comparison_number)
            plt.show()  # Bloquear en la última figura (cierra el script cuando se cierra)
        except Exception as e:
            print(f"[WARNING] No se pudieron mostrar los gráficos: {e}")
            print("   Revisa los archivos guardados en results/")
    else:
        print("\n[OK] Todos los gráficos se guardaron en results/")
        print("   Abre los archivos .png para ver los resultados.")


if __name__ == "__main__":
    try:
        compare_models()
    except KeyboardInterrupt:
        print("\n\n[WARNING] Comparación interrumpida por el usuario.")
    except Exception as e:
        print(f"\n\n[ERROR] Error durante la comparación: {e}")
        import traceback
        traceback.print_exc()

