import { useState, useRef } from "react";
import axios from "axios";
import Webcam from "react-webcam";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:5000";

// Video constraints optimized for mobile and desktop
const videoConstraints = {
  facingMode: "environment", // Back camera on mobile, any available camera on desktop
  width: { ideal: 1280 },
  height: { ideal: 720 },
};

// Mapeo de clases en inglés a español
const CLASS_TRANSLATIONS = {
  Damaged: "Dañado",
  Old: "Viejo",
  Ripe: "Maduro",
  Unripe: "Verde",
};

function App() {
  const [uploadFile, setUploadFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [analysisMode, setAnalysisMode] = useState("classification"); // "classification" | "segmentation"
  const [prediction, setPrediction] = useState(null);
  const [segmentedImage, setSegmentedImage] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [cameraActive, setCameraActive] = useState(false);
  const [capturedPhoto, setCapturedPhoto] = useState(null);
  const [recentPredictions, setRecentPredictions] = useState([]);
  const [loadingGallery, setLoadingGallery] = useState(false);
  const [showGallery, setShowGallery] = useState(false);
  const webcamRef = useRef(null);

  // ---------- helpers ----------
  const handleUploadChange = (e) => {
    const file = e.target.files[0];
    setUploadFile(file || null);
    setPrediction(null);
    setSegmentedImage(null);
    setError("");

    if (file) {
      const url = URL.createObjectURL(file);
      setPreviewUrl(url);
    } else {
      setPreviewUrl(null);
    }
  };

  const handleAnalysisModeChange = (e) => {
    setAnalysisMode(e.target.value);
    setPrediction(null);
    setSegmentedImage(null);
    setError("");
    setCapturedPhoto(null);
  };

  const handleActivateCamera = () => {
    setCameraActive(true);
    setError("");
    setCapturedPhoto(null);
  };

  const handleDeactivateCamera = () => {
    setCameraActive(false);
    setCapturedPhoto(null);
    if (webcamRef.current) {
      const stream = webcamRef.current?.video?.srcObject;
      if (stream) {
        stream.getTracks().forEach((track) => track.stop());
      }
    }
  };

  const classifyWithFile = async (file, sourceType = "upload") => {
    if (!file) {
      setError("Primero selecciona o captura una imagen 🙃");
      return;
    }

    setLoading(true);
    setError("");
    setPrediction(null);

    try {
      const formData = new FormData();
      formData.append("image", file);
      formData.append("source", sourceType); // "upload" o "camera"

      // siempre usamos DenseNet en el backend
      const url = `${API_URL}/predict_class/densenet`;
      const res = await axios.post(url, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });

      setPrediction(res.data);
      
      // Actualizar galería si está visible
      if (showGallery) {
        setTimeout(() => fetchRecentPredictions(), 500);
      }
    } catch (err) {
      console.error(err);
      setError("Error al clasificar la imagen");
    } finally {
      setLoading(false);
    }
  };

  // helper reutilizable para segmentar con cualquier archivo
  const segmentWithFile = async (file) => {
    if (!file) {
      setError("No hay imagen para segmentar 🍅");
      return;
    }

    setLoading(true);
    setError("");
    setSegmentedImage(null);

    try {
      const formData = new FormData();
      formData.append("image", file);

      const res = await axios.post(`${API_URL}/segment`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });

      setSegmentedImage(res.data.masked_image);
      
      // Actualizar galería si está visible
      if (showGallery) {
        setTimeout(() => fetchRecentPredictions(), 500);
      }
    } catch (err) {
      console.error(err);
      setError("Error al segmentar la imagen");
    } finally {
      setLoading(false);
    }
  };

  const handleClassifyUpload = () => classifyWithFile(uploadFile, "upload");

  const handleSegment = () => segmentWithFile(uploadFile);

  // -------- cámara (webcam) --------
  const handleCaptureFromWebcam = async () => {
    if (!webcamRef.current) {
      setError("No se encontró la cámara");
      return;
    }

    if (!cameraActive) {
      setError("Primero debes activar la cámara");
      return;
    }

    const imageSrc = webcamRef.current.getScreenshot();
    if (!imageSrc) {
      setError(
        "No se pudo capturar la foto. Asegúrate de que la cámara esté funcionando."
      );
      return;
    }

    // Validar que realmente se capturó una imagen
    if (imageSrc.length < 100) {
      setError("La foto capturada no es válida. Intenta de nuevo.");
      return;
    }

    // Guardar la foto capturada para previsualizarla
    setCapturedPhoto(imageSrc);
    setError("");

    // dataURL -> File
    const arr = imageSrc.split(",");
    if (arr.length < 2) {
      setError("Error al procesar la imagen capturada");
      return;
    }

    const mime = arr[0].match(/:(.*?);/)[1];
    const bstr = atob(arr[1]);
    let n = bstr.length;
    const u8arr = new Uint8Array(n);
    while (n--) {
      u8arr[n] = bstr.charCodeAt(n);
    }
    const file = new File([u8arr], "camera.jpg", { type: mime });

    // Guarda también como uploadFile por si luego quieres usar los botones de archivo
    setUploadFile(file);

    // Ejecutar según el modo seleccionado
    if (analysisMode === "classification") {
      await classifyWithFile(file, "camera");
    } else if (analysisMode === "segmentation") {
      await segmentWithFile(file);
    }
    
    // Actualizar galería después de capturar
    if (showGallery) {
      fetchRecentPredictions();
    }
  };

  // Obtener últimas 10 predicciones para la galería
  const fetchRecentPredictions = async () => {
    setLoadingGallery(true);
    try {
      const res = await axios.get(`${API_URL}/recent`);
      setRecentPredictions(res.data || []);
    } catch (err) {
      console.error("Error al obtener predicciones recientes:", err);
      setRecentPredictions([]);
    } finally {
      setLoadingGallery(false);
    }
  };

  // Toggle de la galería
  const handleToggleGallery = () => {
    if (!showGallery) {
      fetchRecentPredictions();
    }
    setShowGallery(!showGallery);
  };

  // Formatear fecha
  const formatDate = (dateString) => {
    try {
      const date = new Date(dateString);
      return date.toLocaleString('es-ES', {
        day: '2-digit',
        month: '2-digit',
        year: 'numeric',
        hour: '2-digit',
        minute: '2-digit'
      });
    } catch (e) {
      return dateString;
    }
  };

  // ---------- UI ----------
  return (
    <div className="app-container">
      <main className="app-main">
        <header className="app-header">
          <div className="badge">
            <span>🍅</span>
            <span>Proyecto de Visión por Computador</span>
          </div>

          <h1 className="app-title">
            Laboratorio de Visión del Tomate
          </h1>
          <p className="app-description">
            Sube una imagen, elige si quieres clasificación o segmentación, o usa
            la cámara del portátil para analizar el tomate en tiempo real.
          </p>
        </header>

        {/* Selección de modo de análisis y galería */}
        <section className="mode-section">
          <div className="mode-selector">
            <span className="mode-label">Tipo de análisis:</span>
            <select
              value={analysisMode}
              onChange={handleAnalysisModeChange}
              className="mode-select"
            >
              <option value="classification">Clasificación (DenseNet)</option>
              <option value="segmentation">Segmentación (YOLOv8)</option>
            </select>
          </div>
          <button
            onClick={handleToggleGallery}
            className="btn btn-secondary"
            style={{ whiteSpace: "nowrap" }}
          >
            {showGallery ? "Ocultar Galería" : "Ver Galería (Últimas 10)"}
          </button>
        </section>

        {/* Galería de últimas 10 predicciones */}
        {showGallery && (
          <section className="gallery-section">
            <h2 className="section-title">Últimas 10 Análisis</h2>
            {loadingGallery ? (
              <p className="status-loading">Cargando galería...</p>
            ) : recentPredictions.length === 0 ? (
              <p className="status-loading">No hay análisis guardados aún.</p>
            ) : (
              <div className="gallery-grid">
                {recentPredictions.map((pred) => (
                  <div key={pred.id} className="gallery-item">
                    <div className="gallery-image-container">
                      <img
                        src={`data:image/jpeg;base64,${pred.result_image}`}
                        alt={`${pred.type === 'classification' ? 'Clasificación' : 'Segmentación'} - ${pred.label || 'Tomate'}`}
                        className="gallery-image"
                      />
                      <div className="gallery-badge">
                        {pred.type === 'classification' ? 'Clasificación' : 'Segmentación'}
                      </div>
                    </div>
                    <div className="gallery-info">
                      <div className="gallery-info-row">
                        <strong className="gallery-label">
                          {pred.type === 'classification' 
                            ? (CLASS_TRANSLATIONS[pred.label] || pred.label)
                            : 'Segmentación YOLOv8'}
                        </strong>
                        {pred.confidence && pred.type === 'classification' && (
                          <span className="gallery-confidence">
                            {Math.round(pred.confidence * 100)}%
                          </span>
                        )}
                      </div>
                      <div className="gallery-meta">
                        {pred.source === 'camera' && (
                          <span className="gallery-source">
                            Cámara
                          </span>
                        )}
                        <span className="gallery-date">
                          {formatDate(pred.timestamp)}
                        </span>
                      </div>
                      {pred.model_name && (
                        <span className="gallery-model">
                          Modelo: {pred.model_name}
                        </span>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>
        )}

        {/* Grid principal: upload + cámara */}
        <section className="main-grid">
          {/* ---------- Subir imagen ---------- */}
          <div className="upload-section">
            <h2 className="section-title">
              Imagen desde archivos
            </h2>
            <p className="section-description">
              Selecciona una imagen de un tomate para clasificarla o generar su
              máscara de segmentación.
            </p>

            <input
              type="file"
              accept="image/*"
              onChange={handleUploadChange}
              className="file-input"
            />

            {/* Previsualización de la imagen */}
            {previewUrl && (
              <div className="preview-container">
                <p className="preview-label">
                  Previsualización de la imagen:
                </p>
                <img
                  src={previewUrl}
                  alt="Vista previa del tomate"
                  className="preview-image"
                />
              </div>
            )}

            {/* Botones según modo y solo si hay imagen */}
            {uploadFile && (
              <div className="button-group">
                {analysisMode === "classification" && (
                  <button
                    onClick={handleClassifyUpload}
                    className="btn btn-primary-green"
                  >
                    Clasificar imagen
                  </button>
                )}

                {analysisMode === "segmentation" && (
                  <button
                    onClick={handleSegment}
                    className="btn btn-primary-blue"
                  >
                    Tomate segmentado
                  </button>
                )}
              </div>
            )}
          </div>

          {/* ---------- Cámara ---------- */}
          <div className="camera-section">
            <h2 className="section-title">
              Tomar foto (cámara)
            </h2>
            <p className="section-description">
              Activa la cámara para tomar una foto y analizarla.
            </p>

            {!cameraActive ? (
              <button
                onClick={handleActivateCamera}
                className="btn btn-primary-blue btn-full"
              >
                Activar cámara
              </button>
            ) : (
              <>
                <div className="webcam-container">
                  <Webcam
                    ref={webcamRef}
                    audio={false}
                    screenshotFormat="image/jpeg"
                    videoConstraints={videoConstraints}
                    style={{ width: "100%" }}
                  />
                </div>

                {capturedPhoto && (
                  <div className="preview-container">
                    <p className="preview-label">
                      Foto capturada:
                    </p>
                    <img
                      src={capturedPhoto}
                      alt="Foto capturada"
                      className="captured-image"
                    />
                  </div>
                )}

                <div className="button-group">
                  <button
                    onClick={handleCaptureFromWebcam}
                    disabled={!cameraActive}
                    className={`btn ${analysisMode === "classification" ? "btn-primary-green" : "btn-primary-blue"}`}
                    style={{ flex: 1 }}
                  >
                    {analysisMode === "classification" 
                      ? "Capturar y clasificar foto" 
                      : "Capturar y segmentar foto"}
                  </button>
                  <button
                    onClick={handleDeactivateCamera}
                    className="btn-secondary"
                  >
                    Desactivar
                  </button>
                </div>
              </>
            )}
          </div>
        </section>

        {/* Estado / errores */}
        {loading && (
          <p className="status-loading">Procesando imagen...</p>
        )}
        {error && (
          <p className="status-error">{error}</p>
        )}

        {/* Resultado de clasificación */}
        {prediction && (
          <section className="result-section result-classification">
            <h2 className="result-title">
              Resultado de clasificación
            </h2>
            <p className="result-text">
              Clase predicha:{" "}
              <strong className="result-label">
                {CLASS_TRANSLATIONS[prediction.label] || prediction.label}
              </strong>
              {CLASS_TRANSLATIONS[prediction.label] && (
                <span className="result-original-label">
                  ({prediction.label})
                </span>
              )}
            </p>
          </section>
        )}

        {/* Imagen segmentada */}
        {segmentedImage && (
          <section className="result-section result-segmentation">
            <h2 className="result-title">
              Resultado de segmentación
            </h2>
            <img
              src={`data:image/jpeg;base64,${segmentedImage}`}
              alt="Tomate segmentado"
              className="result-image"
            />
          </section>
        )}
      </main>
    </div>
  );
}

export default App;
