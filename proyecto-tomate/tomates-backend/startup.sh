#!/bin/bash
set -e

echo ">>> Instalando dependencias del sistema para OpenCV (libGL)..."
apt-get update -y
apt-get install -y libgl1 libglib2.0-0

echo "=== Tomates backend startup v3 (auto-detect APP_DIR) ==="

# 1) Intentar usar /home/site/wwwroot como por defecto
APP_DIR="/home/site/wwwroot"

if [ ! -f "$APP_DIR/app.py" ]; then
  echo "⚠️ app.py no está en $APP_DIR. Buscando en /tmp..."

  # 2) Buscar app.py en /tmp (donde Oryx suele descomprimir la app)
  FOUND_APP=$(find /tmp -maxdepth 6 -type f -name "app.py" | head -n 1 || true)

  if [ -z "$FOUND_APP" ]; then
    echo "❌ ERROR: no se encontró app.py ni en /home/site/wwwroot ni en /tmp"
    echo "--- Contenido de /home/site/wwwroot ---"
    ls -R /home/site/wwwroot || true
    echo "--- Contenido de /tmp ---"
    ls -R /tmp || true
    exit 1
  fi

  APP_DIR=$(dirname "$FOUND_APP")
  echo "✅ app.py encontrado en: $FOUND_APP"
fi

cd "$APP_DIR" || exit 1

echo "Directorio actual (APP_DIR): $(pwd)"
echo "Contenido:"
ls

echo "=== Info de Python en este contenedor ==="
python -c "import sys; print('Python:', sys.version)" || echo "Python no responde"

PORT="${PORT:-8000}"
echo ">>> Usando puerto $PORT"

echo ">>> Lanzando app.py..."
exec python app.py
