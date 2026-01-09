from flask import Flask, request, jsonify
import datetime
import os
import io
import base64
import threading
import importlib.util

import numpy as np
from PIL import Image

print("### BACKEND TOMATES v3.5 - build_densenet_model DEFINIDA ###")


# Intentar importar flask_cors sin tumbar la app si no está instalado
try:
    from flask_cors import CORS
    _HAS_CORS = True
except ImportError:
    CORS = None
    _HAS_CORS = False
    print("[WARNING] flask_cors no está instalado; CORS deshabilitado (se usará fallback)")

# For entornos sin tf_keras instalado, desactivar legacy automáticamente
if os.environ.setdefault("TF_USE_LEGACY_KERAS", "1") == "1":
    if importlib.util.find_spec("tf_keras") is None:
        print("[WARNING] TF_USE_LEGACY_KERAS=1 pero el paquete 'tf_keras' no está instalado.")
        print("[WARNING] Cambiando a tf.keras estándar para evitar fallos al cargar el modelo.")
        os.environ["TF_USE_LEGACY_KERAS"] = "0"


# MongoDB imports (estas son rápidas)
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

# Importaciones pesadas (TensorFlow, YOLO) se harán dentro de las funciones
# para no bloquear el inicio de la aplicación
_tf_imported = False
_yolo_imported = False
_tf_module = None
_yolo_module = None


def get_tensorflow():
    """Importa TensorFlow de forma lazy."""
    global _tf_imported, _tf_module
    if not _tf_imported:
        import tensorflow as tf
        _tf_module = tf
        _tf_imported = True
    return _tf_module


def get_yolo():
    """Importa YOLO de forma lazy."""
    global _yolo_imported, _yolo_module
    if not _yolo_imported:
        from ultralytics import YOLO
        _yolo_module = YOLO
        _yolo_imported = True
    return _yolo_module


# -------- CONFIG --------
IMG_SIZE = (180, 180)  # Tamaño usado para entrenar el modelo
# IMPORTANTE: El orden debe coincidir con el orden de entrenamiento (alfabético)
# Índice 0 = Damaged, 1 = Old, 2 = Ripe, 3 = Unripe
CLASS_NAMES = ["Damaged", "Old", "Ripe", "Unripe"]
NUM_CLASSES = len(CLASS_NAMES)

# MongoDB Configuration
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
MONGODB_DB_NAME = os.getenv("MONGODB_DB_NAME", "tomates_db")

# ------------------------

app = Flask(__name__)

# Configurar CORS
if _HAS_CORS:
    # Si flask_cors está instalado, usarlo normal
    CORS(app)
else:
    # Fallback básico de CORS para que el frontend pueda consumir la API
    @app.after_request
    def add_cors_headers(response):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        return response


# ---------- MongoDB Connection ----------
def get_mongo_client():
    """Obtiene el cliente de MongoDB."""
    try:
        client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000)
        client.admin.command('ping')
        return client
    except ConnectionFailure as e:
        print(f"[ERROR] No se pudo conectar a MongoDB: {e}")
        return None
    except Exception as e:
        print(f"[ERROR] Error al conectar con MongoDB: {e}")
        return None


def get_db():
    """Obtiene la base de datos."""
    client = get_mongo_client()
    if client is None:
        return None
    return client[MONGODB_DB_NAME]


def get_predictions_collection():
    """Obtiene la colección de predicciones."""
    db = get_db()
    if db is None:
        return None
    return db["predictions"]


# ---------- MongoDB Functions ----------
def init_db():
    """Inicializa la base de datos (crea índices si es necesario)."""
    collection = get_predictions_collection()
    if collection is None:
        print("[WARNING] No se pudo inicializar la BD (MongoDB no disponible)")
        return

    try:
        collection.create_index("timestamp")
        collection.create_index("model_name")
        collection.create_index("source")
        print("[OK] Base de datos MongoDB inicializada correctamente")
    except Exception as e:
        print(f"[WARNING] Error al crear índices: {e}")


def save_prediction(model_name, source, label, probs,
                    original_image_b64=None, result_image_b64=None):
    """Guarda una predicción en MongoDB con imágenes."""
    collection = get_predictions_collection()
    if collection is None:
        print("[WARNING] No se pudo guardar predicción (MongoDB no disponible)")
        return None

    try:
        prediction_doc = {
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "model_name": model_name,
            "source": source,
            "label": label,
            "probs": [float(p) for p in probs],
            "confidence": float(probs[np.argmax(probs)]),
            "type": "classification"
        }

        if original_image_b64:
            prediction_doc["original_image"] = original_image_b64

        if result_image_b64:
            prediction_doc["result_image"] = result_image_b64
        elif original_image_b64:
            prediction_doc["result_image"] = original_image_b64

        result = collection.insert_one(prediction_doc)
        print(f"[OK] Predicción de clasificación guardada con ID: {result.inserted_id}")
        return str(result.inserted_id)
    except Exception as e:
        print(f"[ERROR] Error al guardar predicción: {e}")
        return None


def save_segmentation(source, result_image_b64,
                      original_image_b64=None, detection_data=None):
    """Guarda una segmentación YOLOv8 en MongoDB (SOLO segmentación, sin labels de clasificación)."""
    collection = get_predictions_collection()
    if collection is None:
        print("[WARNING] No se pudo guardar segmentación (MongoDB no disponible)")
        return None

    try:
        seg_doc = {
            "timestamp": datetime.datetime.utcnow().isoformat(),
            "model_name": "yolov8-seg",
            "source": source,
            "type": "segmentation",
            "result_image": result_image_b64
        }

        if original_image_b64:
            seg_doc["original_image"] = original_image_b64

        if detection_data:
            seg_doc["detections"] = detection_data

        result = collection.insert_one(seg_doc)
        print(f"[OK] Segmentación guardada con ID: {result.inserted_id} (sin label de clasificación)")
        return str(result.inserted_id)
    except Exception as e:
        print(f"[ERROR] Error al guardar segmentación: {e}")
        return None


_db_initialized = False
_db_init_lock = threading.Lock()


def ensure_db_initialized():
    """Inicializa la BD solo una vez, de forma lazy."""
    global _db_initialized
    if not _db_initialized:
        with _db_init_lock:
            if not _db_initialized:
                init_db()
                _db_initialized = True


print("[OK] Flask app inicializada, servidor listo para iniciar")

# ---------- MODELOS (LAZY LOADING) ----------
_densenet_model = None
_seg_model = None
_densenet_lock = threading.Lock()
_seg_lock = threading.Lock()


def build_densenet_model():
    """
    Arquitectura DenseNet121 EXACTA usada en el entrenamiento.
    Usamos weights=None porque vamos a cargar TODOS los pesos desde el .weights.h5.
    """
    tf = get_tensorflow()

    base_model = tf.keras.applications.DenseNet121(
        include_top=False,
        weights=None,  # importante: no descargar imagenet en Azure
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    )

    base_model.trainable = False

    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="DenseNet121_tomates")
    return model


def get_densenet_model():
    """
    Carga SIEMPRE el modelo DenseNet desde el archivo de pesos
    'modelo_tomates_densenet121.weights.h5'.
    Ignoramos por completo el .keras para evitar problemas de versiones de Keras.
    """
    global _densenet_model
    if _densenet_model is None:
        with _densenet_lock:
            if _densenet_model is None:
                import time
                start_time = time.time()

                tf = get_tensorflow()
                print(f"[INFO] TensorFlow backend: {tf.keras.__name__}")

                base_dir = os.path.dirname(os.path.abspath(__file__))
                weights_path = os.path.join(
                    base_dir, "models", "modelo_tomates_densenet121.weights.h5"
                )

                print(f"[INFO] Cargando DenseNet desde pesos .h5: {weights_path}")

                if not os.path.exists(weights_path):
                    print("[ERROR] Archivo de pesos .h5 NO encontrado")
                    _densenet_model = False
                    return None

                try:
                    model = build_densenet_model()
                    model.load_weights(weights_path)

                    _densenet_model = model
                    print(f"[OK] Modelo DenseNet cargado en {time.time() - start_time:.2f}s")
                    print(f"[INFO] Clases configuradas: {CLASS_NAMES}")
                    print(
                        f"[INFO] Orden: 0={CLASS_NAMES[0]}, 1={CLASS_NAMES[1]}, "
                        f"2={CLASS_NAMES[2]}, 3={CLASS_NAMES[3]}"
                    )
                except Exception as e:
                    print(f"[ERROR] Error cargando pesos de DenseNet: {e}")
                    import traceback
                    traceback.print_exc()
                    _densenet_model = False

    return _densenet_model if _densenet_model is not False else None


def get_seg_model():
    """Carga el modelo de segmentación YOLOv8 de forma lazy (solo cuando se necesita)."""
    global _seg_model
    if _seg_model is None:
        with _seg_lock:
            if _seg_model is None:
                print("Cargando modelo de segmentación (YOLOv8-seg)...")
                try:
                    YOLO = get_yolo()
                    _seg_model = YOLO("models/best_seg.pt")
                    print("[OK] Modelo de segmentación cargado correctamente")
                    print("[INFO] Clases del modelo YOLO:", _seg_model.names)
                except Exception as e:
                    print(f"[ERROR] No se pudo cargar el modelo de segmentación: {e}")
                    _seg_model = False
    return _seg_model if _seg_model is not False else None


# ---------- HELPERS -------
def preprocess_image(file_storage):
    """
    Convierte el archivo en un tensor listo para Keras.
    """
    img = Image.open(file_storage).convert("RGB")
    img = img.resize(IMG_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


def model_by_name(name: str):
    """Devuelve el modelo de clasificación según el nombre (carga lazy)."""
    name = name.lower()
    if name == "densenet":
        return get_densenet_model()
    return None


# ---------- ENDPOINTS ----------

@app.route("/predict_class/<model_name>", methods=["POST"])
def predict_class(model_name):
    """
    Recibe: archivo 'image' (form-data)
    Devuelve: etiqueta y probabilidades
    Guarda: predicción con imagen original en MongoDB
    """
    if "image" not in request.files:
        return jsonify({"error": "Falta el archivo 'image'"}), 400

    model = model_by_name(model_name)
    if model is None:
        return jsonify({"error": f"Modelo '{model_name}' no encontrado"}), 400

    file = request.files["image"]
    original_image_b64 = None

    try:
        file.seek(0)
        img_bytes = file.read()
        original_image_b64 = base64.b64encode(img_bytes).decode("utf-8")

        file.seek(0)
        img_tensor = preprocess_image(file)
        preds = model.predict(img_tensor, verbose=0)[0]
        probs = preds.tolist()
        label_idx = int(np.argmax(preds))

        if label_idx >= len(CLASS_NAMES):
            return jsonify({"error": f"Índice de clase fuera de rango: {label_idx}"}), 500

        label = CLASS_NAMES[label_idx]
        confidence = float(preds[label_idx])

        source = request.form.get("source", "upload")

        save_prediction(
            model_name,
            source,
            label,
            probs,
            original_image_b64=original_image_b64
        )

        return jsonify(
            {
                "model": model_name,
                "label": label,
                "label_index": label_idx,
                "confidence": confidence,
                "probs": probs,
            }
        )
    except Exception as e:
        return jsonify({"error": f"Error durante la predicción: {str(e)}"}), 500


@app.route("/segment", methods=["POST"])
def segment():
    """
    Recibe: archivo 'image'
    Devuelve: imagen segmentada en base64
    Guarda: segmentación con imágenes y datos de detección en MongoDB
    """
    seg_model = get_seg_model()
    if seg_model is None:
        return jsonify({"error": "Modelo de segmentación no disponible"}), 500

    if "image" not in request.files:
        return jsonify({"error": "Falta el archivo 'image'"}), 400

    file = request.files["image"]
    tmp_path = None
    original_image_b64 = None

    try:
        file.seek(0)
        img_bytes = file.read()
        original_image_b64 = base64.b64encode(img_bytes).decode("utf-8")

        tmp_path = "tmp_input.jpg"
        file.seek(0)
        file.save(tmp_path)

        results = seg_model(tmp_path, save=False)[0]
        annotated = results.plot()  # numpy array BGR con labels incluidos

        im = Image.fromarray(annotated[:, :, ::-1])  # BGR -> RGB
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        buf.seek(0)
        result_img_bytes = buf.read()

        result_img_b64 = base64.b64encode(result_img_bytes).decode("utf-8")

        detection_data = None
        if results.boxes is not None and len(results.boxes) > 0:
            detection_data = []
            for box in results.boxes:
                detection_data.append({
                    "class": int(box.cls[0].item()) if len(box.cls) > 0 else None,
                    "confidence": float(box.conf[0].item()) if len(box.conf) > 0 else None,
                    "xyxy": box.xyxy[0].tolist() if len(box.xyxy) > 0 else None
                })

        source = request.form.get("source", "upload")

        save_segmentation(
            source=source,
            result_image_b64=result_img_b64,
            original_image_b64=original_image_b64,
            detection_data=detection_data
        )

        return jsonify({"masked_image": result_img_b64})
    except Exception as e:
        return jsonify({"error": f"Error durante la segmentación: {str(e)}"}), 500
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


@app.route("/history", methods=["GET"])
def history():
    """Devuelve las últimas 20 predicciones guardadas en MongoDB"""
    collection = get_predictions_collection()
    if collection is None:
        return jsonify({"error": "Base de datos no disponible"}), 500

    try:
        predictions = list(
            collection.find(
                {},
                {"_id": 0}
            )
            .sort("timestamp", -1)
            .limit(20)
        )

        for pred in predictions:
            if 'probs' in pred and isinstance(pred['probs'], list):
                pred['probs'] = [str(p) for p in pred['probs']]

        return jsonify(predictions)
    except Exception as e:
        return jsonify({"error": f"Error al obtener historial: {str(e)}"}), 500


@app.route("/recent", methods=["GET"])
def recent():
    """Devuelve las últimas 10 predicciones con imágenes para la galería"""
    collection = get_predictions_collection()
    if collection is None:
        return jsonify({"error": "Base de datos no disponible"}), 500

    try:
        predictions = list(
            collection.find(
                {"result_image": {"$exists": True}},
                {
                    "_id": 1,
                    "timestamp": 1,
                    "model_name": 1,
                    "source": 1,
                    "label": 1,
                    "type": 1,
                    "confidence": 1,
                    "result_image": 1,
                    "original_image": 1,
                    "detections": 1
                }
            )
            .sort("timestamp", -1)
            .limit(10)
        )

        for pred in predictions:
            pred["id"] = str(pred.pop("_id"))

        return jsonify(predictions)
    except Exception as e:
        return jsonify({"error": f"Error al obtener predicciones recientes: {str(e)}"}), 500


@app.route("/", methods=["GET"])
def root():
    """Endpoint raíz para verificar que el servidor está funcionando."""
    ensure_db_initialized()
    return jsonify({"status": "ok", "message": "Tomates API funcionando"})


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint que no requiere inicialización."""
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
