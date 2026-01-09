import tensorflow as tf

MODEL_PATH = "models/modelo_tomates_densenet121.keras"
WEIGHTS_PATH = "models/modelo_tomates_densenet121.weights.h5"

print("Cargando modelo desde:", MODEL_PATH)
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

print("Guardando solo los pesos en:", WEIGHTS_PATH)
model.save_weights(WEIGHTS_PATH)

print("Listo: pesos exportados correctamente.")
