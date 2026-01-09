# 🍅 Frontend - Interfaz de Detección de Tomates

Interfaz web moderna desarrollada con React para interactuar con la API de detección de tomates.

## 📋 Características

- **Clasificación de Imágenes**: Sube imágenes o usa la cámara para clasificar tomates
- **Segmentación**: Visualiza segmentación de tomates con YOLOv8
- **Galería de Resultados**: Muestra las últimas 10 predicciones guardadas
- **Cámara Web**: Captura fotos directamente desde el navegador
- **Diseño Responsive**: Funciona en desktop y móvil
- **Tiempo Real**: Actualización automática de resultados

## 🚀 Inicio Rápido

### Instalación

```bash
# Instalar dependencias
npm install
```

### Configuración

Crear archivo `.env.local`:

```env
VITE_API_URL=http://localhost:5000
```

### Ejecución en Desarrollo

```bash
npm run dev
```

La aplicación estará disponible en `http://localhost:5173`

### Build para Producción

```bash
npm run build
```

Los archivos estáticos estarán en `dist/`

## 🎨 Uso de la Aplicación

### Clasificación

1. Selecciona "Clasificación (DenseNet)" en el selector
2. Sube una imagen o activa la cámara
3. Haz clic en "Clasificar imagen"
4. Verás el resultado con la clase predicha y confianza

### Segmentación

1. Selecciona "Segmentación (YOLOv8)" en el selector
2. Sube una imagen o activa la cámara
3. Haz clic en "Tomate segmentado"
4. Verás la imagen con los polígonos de segmentación

### Galería

1. Haz clic en "Ver Galería (Últimas 10)"
2. Explora las últimas predicciones guardadas
3. Cada elemento muestra:
   - Imagen resultante
   - Tipo de análisis
   - Clase predicha (si es clasificación)
   - Confianza
   - Fecha y hora
   - Fuente (cámara o upload)

## 📁 Estructura

```
tomates-frontend/
├── src/
│   ├── App.jsx              # Componente principal
│   ├── App.css              # Estilos
│   ├── main.jsx             # Punto de entrada
│   └── index.css            # Estilos globales
├── public/                  # Archivos estáticos
├── package.json             # Dependencias
├── vite.config.js           # Configuración de Vite
└── vercel.json              # Configuración de Vercel (opcional)
```

## 🛠️ Tecnologías

- **React 19**: Framework UI
- **Vite**: Build tool y dev server
- **Axios**: Cliente HTTP para API
- **React Webcam**: Componente para cámara web

## 🔧 Configuración

### Variables de Entorno

| Variable | Descripción | Valor por Defecto |
|----------|-------------|-------------------|
| `VITE_API_URL` | URL del backend | `http://localhost:5000` |

## 📦 Scripts Disponibles

- `npm run dev`: Inicia servidor de desarrollo
- `npm run build`: Construye para producción
- `npm run preview`: Previsualiza build de producción
- `npm run lint`: Ejecuta linter

## 🎯 Funcionalidades Detalladas

### Clasificación

- **Modelo**: DenseNet121
- **Clases**: Damaged, Old, Ripe, Unripe
- **Salida**: Clase predicha + probabilidades
- **Visualización**: Etiqueta traducida al español

### Segmentación

- **Modelo**: YOLOv8-seg
- **Salida**: Imagen con máscaras de segmentación
- **Visualización**: Imagen anotada con polígonos

### Cámara Web

- **Activación**: Botón "Activar cámara"
- **Captura**: Botón "Capturar y [clasificar/segmentar] foto"
- **Desactivación**: Botón "Desactivar"
- **Optimización**: Configurada para móvil y desktop

### Galería

- **Fuente**: Endpoint `/recent` del backend
- **Actualización**: Automática después de nuevas predicciones
- **Información**: Muestra metadatos completos de cada predicción

## 🚀 Despliegue

### Vercel

El proyecto incluye `vercel.json` para despliegue en Vercel:

```bash
vercel
```

### Netlify

```bash
npm run build
# Subir carpeta dist/ a Netlify
```

### Variables de Entorno en Producción

Configurar `VITE_API_URL` con la URL del backend en producción.