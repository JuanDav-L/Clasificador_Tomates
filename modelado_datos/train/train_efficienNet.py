"""
Script de entrenamiento para el modelo EfficientNetB0.
Estructura similar al entrenamiento de DenseNet121.
"""

import sys
from pathlib import Path

# Añadir el directorio raíz al path
sys.path.insert(0, str(Path(__file__).parent.parent))

import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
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


# Nombres específicos para este modelo
MODEL_NAME = "EfficientNetB0_tomates"
MODEL_ARCH = "EfficientNetB0"
MODEL_PATH = config.MODELS_DIR / "modelo_tomates_efficientnetb0"


def build_efficientnetb0_model(
    img_size: tuple,
    num_classes: int,
    dropout_rate: float = 0.3,
    learning_rate: float = 5e-4,
) -> tf.keras.Model:
    """
    Construye el modelo EfficientNetB0 para clasificación de tomates.
    """
    base_model = EfficientNetB0(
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

    model = tf.keras.Model(inputs, outputs, name=MODEL_NAME)

    # Compilar el modelo
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def train_model():
    """Función principal para entrenar el modelo EfficientNetB0."""
    print("=" * 60)
    print("ENTRENAMIENTO DE MODELO EfficientNetB0")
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
    print("\n[2/6] Construyendo modelo EfficientNetB0...")
    model = build_efficientnetb0_model(
        img_size=config.IMG_SIZE,
        num_classes=num_classes,
        dropout_rate=config.DROPOUT_RATE,
        learning_rate=config.LEARNING_RATE,
    )

    model.summary()

    # [3/6] Configurando callbacks
    print("\n[3/6] Configurando callbacks...")

    ckpt_path = config.MODELS_DIR / "efficientnetb0_best_checkpoint.keras"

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
            filename=str(config.LOGS_DIR / "training_log_efficientnetb0.csv"),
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

    metrics = calculate_metrics(y_true, y_pred, class_names)

    # Mostrar métricas
    print("\n" + "=" * 60)
    print(f"MÉTRICAS FINALES - {MODEL_NAME}")
    print("=" * 60)
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"Recall (macro): {metrics['recall_macro']:.4f}")
    print(f"F1-score (macro): {metrics['f1_macro']:.4f}")
    print(f"Precision (weighted): {metrics['precision_weighted']:.4f}")
    print(f"Recall (weighted): {metrics['recall_weighted']:.4f}")
    print(f"F1-score (weighted): {metrics['f1_weighted']:.4f}")

    # Guardar métricas
    save_metrics_report(metrics, MODEL_NAME, config.RESULTS_DIR)

    # Visualizar resultados
    plot_confusion_matrix(
        np.array(metrics["confusion_matrix"]),
        class_names,
        title=f"Matriz de Confusión - {MODEL_NAME}",
        save_path=config.RESULTS_DIR
        / f"confusion_matrix_{MODEL_NAME.lower()}.png",
    )

    plot_training_history(
        history.history,
        title=f"Historial de Entrenamiento - {MODEL_NAME}",
        save_path=config.RESULTS_DIR
        / f"training_history_{MODEL_NAME.lower()}.png",
    )

    # Guardar modelo con metadata en formato SavedModel (tf)
    metadata = ModelMetadata(
        model_name=MODEL_NAME,
        model_architecture=MODEL_ARCH,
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
        MODEL_PATH,
        metadata,
        save_format="tf",
    )

    print("\n" + "=" * 60)
    print("ENTRENAMIENTO COMPLETADO - EfficientNetB0")
    print("=" * 60)
    print(f"[OK] Modelo guardado en: {MODEL_PATH}")
    print(
        f"[OK] Metadata guardada en: "
        f"{MODEL_PATH.parent / f'{MODEL_PATH.stem}_metadata.json'}"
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
