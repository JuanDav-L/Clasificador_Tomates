"""
API Flask para inferencia de modelos de detección de tomates.
"""
import sys
from pathlib import Path

# Añadir el directorio raíz al path
sys.path.insert(0, str(Path(__file__).parent.parent))

import os
from flask import Flask, request, jsonify, render_template_string
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image
import io

import config
from inference.predict import TomatoPredictor

# Inicializar Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Inicializar predictor (se carga una vez al inicio)
predictor = None


def init_predictor():
    """Inicializa el predictor cargando el modelo."""
    global predictor
    try:
        predictor = TomatoPredictor(config.BEST_MODEL_PATH)
        print(f"[OK] API iniciada con modelo: {predictor.metadata.model_name}")
    except Exception as e:
        print(f"[ERROR] Error cargando el modelo: {e}")
        raise


@app.route('/', methods=['GET'])
def index():
    """Página principal con interfaz para subir imágenes."""
    html_template = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Detección de Tomates - API</title>
        <style>
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                max-width: 800px;
                margin: 50px auto;
                padding: 20px;
                background-color: #f5f5f5;
            }
            h1 {
                color: #333;
                text-align: center;
            }
            .container {
                background: white;
                padding: 30px;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }
            .upload-area {
                border: 2px dashed #ccc;
                border-radius: 10px;
                padding: 40px;
                text-align: center;
                margin: 20px 0;
                cursor: pointer;
                transition: all 0.3s;
            }
            .upload-area:hover {
                border-color: #4CAF50;
                background-color: #f9f9f9;
            }
            input[type="file"] {
                display: none;
            }
            button {
                background-color: #4CAF50;
                color: white;
                padding: 12px 30px;
                border: none;
                border-radius: 5px;
                cursor: pointer;
                font-size: 16px;
                margin: 10px 5px;
            }
            button:hover {
                background-color: #45a049;
            }
            #preview {
                max-width: 100%;
                margin: 20px 0;
                border-radius: 5px;
            }
            #result {
                margin-top: 20px;
                padding: 20px;
                background-color: #e8f5e9;
                border-radius: 5px;
                display: none;
            }
            .class-item {
                padding: 10px;
                margin: 5px 0;
                background: white;
                border-radius: 5px;
            }
            .confidence-bar {
                height: 20px;
                background: #4CAF50;
                border-radius: 3px;
                margin-top: 5px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Detección de Tomates</h1>
            <p style="text-align: center; color: #666;">
                Sube una imagen de tomate para clasificarla
            </p>
            
            <div class="upload-area" onclick="document.getElementById('fileInput').click()">
                <p>📁 Haz clic para seleccionar una imagen</p>
                <input type="file" id="fileInput" accept="image/*" onchange="handleFileSelect(event)">
            </div>
            
            <img id="preview" style="display:none;">
            
            <div style="text-align: center;">
                <button onclick="predictImage()">🔍 Predecir</button>
                <button onclick="clearImage()">🗑️ Limpiar</button>
            </div>
            
            <div id="result"></div>
        </div>
        
        <script>
            let selectedFile = null;
            
            function handleFileSelect(event) {
                const file = event.target.files[0];
                if (file) {
                    selectedFile = file;
                    const reader = new FileReader();
                    reader.onload = function(e) {
                        const preview = document.getElementById('preview');
                        preview.src = e.target.result;
                        preview.style.display = 'block';
                    };
                    reader.readAsDataURL(file);
                }
            }
            
            function predictImage() {
                if (!selectedFile) {
                    alert('Por favor selecciona una imagen primero.');
                    return;
                }
                
                const formData = new FormData();
                formData.append('image', selectedFile);
                
                fetch('/predict', {
                    method: 'POST',
                    body: formData
                })
                .then(response => response.json())
                .then(data => {
                    if (data.error) {
                        document.getElementById('result').innerHTML = 
                            '<div style="color: red; padding: 20px;">Error: ' + data.error + '</div>';
                    } else {
                        let html = '<h3>Resultado de la Predicción</h3>';
                        html += '<p><strong>Clase predicha:</strong> ' + data.predicted_class + '</p>';
                        html += '<p><strong>Confianza:</strong> ' + (data.confidence * 100).toFixed(2) + '%</p>';
                        html += '<h4>Probabilidades por clase:</h4>';
                        
                        for (const [className, prob] of Object.entries(data.all_probabilities)) {
                            const percentage = (prob * 100).toFixed(2);
                            html += '<div class="class-item">';
                            html += '<strong>' + className + ':</strong> ' + percentage + '%';
                            html += '<div class="confidence-bar" style="width: ' + percentage + '%;"></div>';
                            html += '</div>';
                        }
                        
                        document.getElementById('result').innerHTML = html;
                        document.getElementById('result').style.display = 'block';
                    }
                })
                .catch(error => {
                    document.getElementById('result').innerHTML = 
                        '<div style="color: red; padding: 20px;">Error: ' + error + '</div>';
                });
            }
            
            function clearImage() {
                selectedFile = null;
                document.getElementById('fileInput').value = '';
                document.getElementById('preview').style.display = 'none';
                document.getElementById('result').style.display = 'none';
            }
        </script>
    </body>
    </html>
    """
    return render_template_string(html_template)


@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint para predecir la clase de una imagen."""
    global predictor
    
    if predictor is None:
        return jsonify({'error': 'Modelo no inicializado'}), 500
    
    if 'image' not in request.files:
        return jsonify({'error': 'No se proporcionó ninguna imagen'}), 400
    
    file = request.files['image']
    
    if file.filename == '':
        return jsonify({'error': 'No se seleccionó ningún archivo'}), 400
    
    try:
        # Leer imagen
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convertir a RGB si es necesario
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Guardar temporalmente para usar el predictor
        temp_path = Path(config.LOGS_DIR) / secure_filename(file.filename)
        image.save(temp_path)
        
        # Realizar predicción
        result = predictor.predict(temp_path, return_probs=True)
        
        # Eliminar archivo temporal
        temp_path.unlink(missing_ok=True)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    """Endpoint de salud para verificar que la API está funcionando."""
    global predictor
    
    status = {
        'status': 'healthy' if predictor is not None else 'model_not_loaded',
        'model_name': predictor.metadata.model_name if predictor else None,
        'classes': predictor.metadata.class_names if predictor else None
    }
    
    return jsonify(status)


@app.route('/model_info', methods=['GET'])
def model_info():
    """Endpoint para obtener información del modelo."""
    global predictor
    
    if predictor is None:
        return jsonify({'error': 'Modelo no inicializado'}), 500
    
    info = {
        'model_name': predictor.metadata.model_name,
        'model_architecture': predictor.metadata.model_architecture,
        'num_classes': predictor.metadata.num_classes,
        'class_names': predictor.metadata.class_names,
        'class_indices': predictor.metadata.class_indices,
        'img_size': predictor.metadata.img_size,
        'training_date': predictor.metadata.training_date
    }
    
    return jsonify(info)


if __name__ == '__main__':
    print("Iniciando API Flask...")
    init_predictor()
    
    print(f"\n[OK] API disponible en: http://{config.API_HOST}:{config.API_PORT}")
    print(f"[OK] Página principal: http://{config.API_HOST}:{config.API_PORT}/")
    print(f"[OK] Endpoint de predicción: http://{config.API_HOST}:{config.API_PORT}/predict")
    print(f"[OK] Health check: http://{config.API_HOST}:{config.API_PORT}/health")
    print(f"[OK] Info del modelo: http://{config.API_HOST}:{config.API_PORT}/model_info")
    print("\nPresiona Ctrl+C para detener el servidor.\n")
    
    app.run(
        host=config.API_HOST,
        port=config.API_PORT,
        debug=config.API_DEBUG
    )

