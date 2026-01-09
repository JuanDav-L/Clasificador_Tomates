"""
Script de entrenamiento para el modelo DenseNet121.
Este es el modelo seleccionado como mejor según la comparación.
"""
import sys
from pathlib import Path

# Añadir el directorio raíz al path
sys.path.insert(0, str(Path(__file__).parent.parent))

import tensorflow as tf
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    CSVLogger
)
from datetime import datetime
import numpy as np

import config
from utils.data_utils import create_data_generators, get_class_names_from_generator
from utils.metrics import (
    calculate_metrics,
    plot_confusion_matrix,
    plot_training_history,
    save_metrics_report,
)
from utils.model_utils import save_model_with_metadata, ModelMetadata


def build_densenet121_model(
    img_size: tuple,
    num_classes: int,
    dropout_rate: float = 0.3,
    learning_rate: float = 5e-4,
) -> tf.keras.Model:
    """
    Construye el modelo DenseNet121 para clasificación de tomates.
    """
    # Base pre-entrenada de DenseNet121
    base_model = DenseNet121(
        weights="imagenet",
        include_top=False,
        input_shape=(img_size[0], img_size[1], 3),
    )

    # Congelar las capas base
    base_model.trainable = False

    # Construir el modelo completo
    inputs = tf.keras.Input(shape=(img_size[0], img_size[1], 3))
    x = base_model(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(dropout_rate)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="DenseNet121_tomates")

    # Compilar el modelo
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def train_model():
    """Función principal para entrenar el modelo DenseNet121."""
    print("=" * 60)
    print("ENTRENAMIENTO DE MODELO DenseNet121")
    print("=" * 60)

    # Validar rutas
    config.validate_paths()

    # Crear generadores de datos
    print("\n[1/6] Creando generadores de datos...")
    train_generator, val_generator = create_data_generators()

    # Obtener información de las clases
    class_names, class_indices = get_class_names_from_generator(train_generator)
    num_classes = train_generator.num_classes

    print(f"[OK] Clases detectadas: {class_names}")
    print(f"[OK] Número de clases: {num_classes}")
    print(f"[OK] Imágenes de entrenamiento: {train_generator.samples}")
    print(f"[OK] Imágenes de validación: {val_generator.samples}")

    # Construir el modelo
    print("\n[2/6] Construyendo modelo DenseNet121...")
    model = build_densenet121_model(
        img_size=config.IMG_SIZE,
        num_classes=num_classes,
        dropout_rate=config.DROPOUT_RATE,
        learning_rate=config.LEARNING_RATE,
    )

    model.summary()

    # [3/6] Configurando callbacks
    print("\n[3/6] Configurando callbacks...")

    # Ruta separada para checkpoint en formato .keras
    ckpt_path = config.MODELS_DIR / "densenet121_best_checkpoint.keras"

    callbacks = [
        ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
        CSVLogger(
            filename=str(config.LOGS_DIR / "training_log.csv"),
            append=False,
        ),
    ]

    # Entrenar el modelo
    print("\n[4/6] Iniciando entrenamiento...")
    print(f"   Épocas: {config.EPOCHS}")
    print(f"   Batch size: {config.BATCH_SIZE}")
    print(f"   Learning rate: {config.LEARNING_RATE}")

    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=config.EPOCHS,
        steps_per_epoch=train_generator.samples // train_generator.batch_size,
        validation_steps=val_generator.samples // val_generator.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # Evaluar el modelo
    print("\n[5/6] Evaluando modelo...")
    val_loss, val_accuracy = model.evaluate(val_generator, verbose=0)
    print(f"[OK] Loss de validación: {val_loss:.4f}")
    print(f"[OK] Accuracy de validación: {val_accuracy:.4f}")

    # Calcular métricas completas
    print("\n[6/6] Calculando métricas detalladas...")
    val_generator.reset()
    predictions = model.predict(val_generator, verbose=0)
    y_pred = np.argmax(predictions, axis=1)
    y_true = val_generator.classes

    # Calcular métricas
    metrics = calculate_metrics(y_true, y_pred, class_names)

    # Mostrar métricas
    print("\n" + "=" * 60)
    print("MÉTRICAS FINALES")
    print("=" * 60)
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"Recall (macro): {metrics['recall_macro']:.4f}")
    print(f"F1-score (macro): {metrics['f1_macro']:.4f}")
    print(f"Precision (weighted): {metrics['precision_weighted']:.4f}")
    print(f"Recall (weighted): {metrics['recall_weighted']:.4f}")
    print(f"F1-score (weighted): {metrics['f1_weighted']:.4f}")

    # Guardar métricas
    save_metrics_report(metrics, config.BEST_MODEL_NAME, config.RESULTS_DIR)

    # Visualizar resultados
    plot_confusion_matrix(
        np.array(metrics["confusion_matrix"]),
        class_names,
        title=f"Matriz de Confusión - {config.BEST_MODEL_NAME}",
        save_path=config.RESULTS_DIR
        / f"confusion_matrix_{config.BEST_MODEL_NAME.lower()}.png",
    )

    plot_training_history(
        history.history,
        title=f"Historial de Entrenamiento - {config.BEST_MODEL_NAME}",
        save_path=config.RESULTS_DIR
        / f"training_history_{config.BEST_MODEL_NAME.lower()}.png",
    )

    # Guardar modelo con metadata en formato SavedModel (tf)
    metadata = ModelMetadata(
        model_name=config.BEST_MODEL_NAME,
        model_architecture="DenseNet121",
        num_classes=num_classes,
        class_names=class_names,
        class_indices=class_indices,
        img_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        epochs_trained=len(history.history["loss"]),
        learning_rate=config.LEARNING_RATE,
        dropout_rate=config.DROPOUT_RATE,
        training_date=datetime.now().isoformat(),
        metrics=metrics,
    )

    save_model_with_metadata(
        model,
        config.BEST_MODEL_PATH,  # e.g. models/modelo_tomates_densenet121
        metadata,
        save_format="tf",        # SavedModel (carpeta)
    )

    print("\n" + "=" * 60)
    print("ENTRENAMIENTO COMPLETADO")
    print("=" * 60)
    print(f"[OK] Modelo guardado en: {config.BEST_MODEL_PATH}")
    print(
        f"[OK] Metadata guardada en: "
        f"{config.BEST_MODEL_PATH.parent / f'{config.BEST_MODEL_PATH.stem}_metadata.json'}"
    )
    print(f"[OK] Métricas guardadas en: {config.RESULTS_DIR}")
    print(f"[OK] Logs guardados en: {config.LOGS_DIR}")

    return model, history, metrics


if __name__ == "__main__":
    try:
        train_model()
    except KeyboardInterrupt:
        print("\n\n[WARNING] Entrenamiento interrumpido por el usuario.")
    except Exception as e:
        print(f"\n\n[ERROR] Error durante el entrenamiento: {e}")
        import traceback

        traceback.print_exc()
