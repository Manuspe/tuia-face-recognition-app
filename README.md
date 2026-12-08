# TP1 - Sistema de Reconocimiento Facial

**Alumno:** Emanuel Speranza (TUIA - FCEIA, UNR)

Trabajo práctico de detección, alineación y reconocimiento facial integrado en una aplicación web con FastAPI, pgvector y Gradio.

> 📄 El enunciado completo del trabajo práctico está en [ENUNCIADO.md](ENUNCIADO.md).

## Objetivo del backend

Implementar una API asincrónica en Python que permita:

- Registrar identidades (`/insert`)
- Ejecutar inferencia sobre una imagen (`/predict`)
- Consultar el estado del procesamiento asincrónico (`/status/{job_id}`)

La API responde `HTTP 202` con un `job_id` y luego permite consultar el resultado con estado:

```json
{
  "status": "done | inProgress | failed",
  "link": "url | none"
}
```

## Estructura

```text
tuia-face-recognition-app/
├── 1-pre-processing.ipynb       # Parte 1: dataset y preprocesamiento
├── 2-train.ipynb                # Parte 2: entrenamiento y comparación de modelos
├── src/
│   ├── app/
│   │   └── main.py              # App FastAPI + /health
│   ├── frontend/                # UI Gradio provista por la cátedra
│   │   ├── app.py
│   │   └── gradio_ui.py
│   └── lib/
│       ├── api.py               # Endpoints /upload, /insert, /predict, /status, /files
│       ├── config.py            # Configuración vía .env
│       ├── schemas.py
│       ├── models/
│       │   └── custom_cnn.py    # Red convolucional propia y exportación a ONNX
│       ├── vision/
│       │   └── face_pipeline.py # Detección SCRFD, alineación y preprocesamiento
│       ├── services/
│       │   ├── face_service.py  # Servicio principal de rostros y embeddings
│       │   └── task_manager.py
│       └── storage/
│           ├── base.py
│           ├── embedding_store.py   # Persistencia en JSON
│           └── pgvector_store.py    # Persistencia en PostgreSQL + pgvector
├── models/                      # Modelos ONNX (.onnx), no se versionan
├── output/                      # Imágenes subidas y resultados, no se versiona
├── requirements.txt
├── Dockerfile
├── Dockerfile.frontend
├── docker-compose.yml
├── .env.docker.example
└── .env.local.example
```

# Preparando el ambiente local

## Requisitos para trabajar de forma local

- Python 3.12
- Docker

## Configurá tu modelo

Descargá los archivos desde `https://drive.google.com/drive/folders/174FR-y0Gxnc5qVAUEmC6XsxA9S0RdxhJ?usp=sharing` (generados en `2-train.ipynb`) y copialos en `models/`:

- `models/w600k_r50.onnx` (modelo principal, embeddings de 512 dimensiones, entrada de 112x112)
- `models/det_10g.onnx` (detector SCRFD; si `DETECTOR_MODEL_NAME` se deja vacío en `.env`, InsightFace lo baja solo)
- `models/custom_cnn.onnx` (opcional, CNN propia de 256 dimensiones; para usarla cambiar `MODEL_NAME=custom_cnn.onnx` y `EMBEDDING_DIM=256` en `.env`)

El umbral operativo calibrado (`SIMILARITY_THRESHOLD=0.38`) ya viene configurado en `.env.docker.example` y `.env.local.example`.

> El backend no arranca si no existe el archivo `models/<MODEL_NAME>`.

Con docker compose, el entorno reinicia la aplicación y actualiza el código automáticamente al detectar cambios. Lo mismo ocurre en local si usan `--reload`.

El reinicio automático puede no funcionar en algunas versiones de Docker Desktop para *Windows*. En ese caso, vuelvan a correr los comandos del siguiente apartado para actualizar el código dentro de Docker.

## Opción 1 - Corriendo dentro de Docker

### 1. Construí y corré la aplicación

Ajustá el archivo **.env.docker.example** a tus necesidades. Luego corré desde la terminal:

```bash
docker compose build
docker compose up -d
```

## Opción 2 - Configurando el ambiente local

### 1. Instalá uv

Para usuarios de Linux o Mac:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Para usuarios de Windows:

```bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

[Documentación de uv](https://docs.astral.sh/uv/getting-started/installation/).

### 2. Configurá un ambiente virtual con Python 3.12

```bash
uv venv --python 3.12 .venv
```

### 3. Activá el ambiente virtual

```bash
source .venv/bin/activate
```

### 4. Instalá las dependencias

```bash
uv pip install -r requirements.txt
```

### 5. Iniciá la base de datos

```bash
docker compose up postgres -d
```

### 6. Iniciá el frontend

```bash
cd src
uvicorn frontend.app:app --port 8080
```

### 7. Iniciá el backend

Ajustá el archivo *.env.local.example* a tus necesidades. Desde la carpeta `src`, en otra terminal:

```bash
cp ../models/<NOMBRE_DE_TU_MODELO> models/
cp ../.env.local.example .env
uvicorn app.main:app --reload --port 8000
```

## Configuración

No hardcodeen parámetros: configúrenlos mediante `.env`.

1. Para la ejecución local, copien `.env.local.example` a `src/.env`.
2. Ajusten las variables del modelo, los paths y el threshold.
3. Configuren el detector: `DETECTOR_MODEL_NAME` (opcional, archivo `.pth`/`.onnx` en `models/`), `DET_SCORE_THRESHOLD`, `DET_INPUT_SIZE`, `MIN_FACE_SIZE` y `ALIGN_MARGIN`. Si su detector viene de una librería, sobrescriban `_load_detector` en `face_service.py`.
4. Opcional (habilitado por defecto): configuren la conexión a PostgreSQL + pgvector (`USE_PGVECTOR`). Con `USE_PGVECTOR=false`, los embeddings se guardan en un archivo JSON (`EMBEDDINGS_PATH`).

## Endpoints

- Backend: `http://localhost:8000` (documentación Swagger en `http://localhost:8000/docs`)
- PostgreSQL/pgvector: `localhost:5432`
- Frontend (provisto por la cátedra): `http://localhost:8080`

## Pipeline

### Provisto por la cátedra

- API asincrónica (`/upload`, `/insert`, `/predict`, `/status`) y manejo de jobs.
- Carga del modelo (`.pth` / `.onnx`) desde `models/`.
- Búsqueda por similitud configurable (`cosine` o `l2`) e identificación (`identify`).
- Manejo de desconocidos con `SIMILARITY_THRESHOLD`.
- Persistencia configurable en JSON o en PostgreSQL + pgvector (`USE_PGVECTOR`).
- Frontend para registrar identidades, predecir y visualizar los resultados (cajas, etiquetas y keypoints).

### Implementación propia (`src/lib/services/face_service.py` y `src/lib/vision/face_pipeline.py`)

Tanto las notebooks como el backend usan las mismas funciones de `face_pipeline.py`:

1. `detect_faces`: detecta rostros con SCRFD (`det_10g.onnx`) con fallback automático de padding (40%) para retratos recortados cerca del borde, descarta detecciones con score menor a `DET_SCORE_THRESHOLD` o lado menor a `MIN_FACE_SIZE`, y devuelve las cajas `(x1, y1, x2, y2)`.
2. `align_face`: busca los 5 puntos clave en un recorte ampliado según `ALIGN_MARGIN` (o en la imagen entera si no hay buen solapamiento), alinea con `norm_crop` a `112x112` en BGR y devuelve los keypoints relativos a `(x1, y1)`.
3. `extract_embedding_from_face`: pasa la imagen a RGB escalada en `[-1, 1]`, corre el modelo (`.onnx` o `.pth`) y normaliza el vector resultante con norma L2.

## Modelo y comparación

- **Notebooks en Google Colab:**
  - Parte 1 (`1-pre-processing.ipynb`): https://colab.research.google.com/drive/1GabPBJ59yoUVbKd2y3OAqoW4YLPLOW-n?usp=sharing
  - Parte 2 (`2-train.ipynb`): https://colab.research.google.com/drive/1G3d3ZE_9a2Ob8By8gIayr4QIpdqy6W34?usp=sharing
- **Modelo usado en la app:** ArcFace ResNet50 (`w600k_r50.onnx` del paquete `buffalo_l` de InsightFace, embeddings de 512 dimensiones, licencia de investigación / uso no comercial).
- **Link de descarga de los modelos:** `https://drive.google.com/drive/folders/174FR-y0Gxnc5qVAUEmC6XsxA9S0RdxhJ?usp=sharing`.
- **Modelo propio comparado:** `CustomFaceCNN` (`src/lib/models/custom_cnn.py`), red convolucional de 4 y 5 bloques (`Conv2d 3x3 + BatchNorm + ReLU + MaxPool`), `AdaptiveAvgPool2d`, `Dropout` y embedding de 256 dimensiones normalizado con L2. Se probaron 3 configuraciones sobre las 85 clases conocidas; la mejor variante (`Exp2_Reg_5b_Aug`: 5 bloques, aumentación *online*, `Dropout(0.3)` y `AdamW`) alcanzó `85.07%` de accuracy en `val_closed` (`9.06 MB`).
- **Umbral de similitud (`SIMILARITY_THRESHOLD`):** **`0.38`** (`0.3762` calibrado en escenario 1:N open-set sobre validación `val_closed + val_open` minimizando `FAR_1N + FRR_1N`; como referencia, el EER 1:1 en `val_open` fue `0.1222` para ArcFace y `0.2901` para la CNN propia).

| Métrica | CNN propia (`Exp2_Reg_5b_Aug`) | ArcFace (`w600k_r50.onnx`) |
|---|---|---|
| AUC (1:1 en `test_open`) | `0.8577` | `0.9980` |
| EER (1:1 en `test_open`) | `0.2201` | `0.0034` |
| TAR @ FAR=1e-2 / 1e-3 | `0.2090` / `0.0727` | `0.9965` / `0.9952` |
| Top-1 / Top-5 (1:N en `test_closed`) | `0.8211` / `0.9475` | `0.9965` / `0.9977` |
| Precision / Recall / F1 (macro) | `0.827 / 0.819 / 0.818` | `0.996 / 0.996 / 0.996` |
| Acierto conocidas c/umbral (1:N) | `0.5817` (`thr=0.8675`) | `0.9931` (`thr=0.3762`) |
| Rechazo `unknown` (1:N en `test_open`) | `0.8775` | `1.0000` |
| Clustering `test_open` (ARI / NMI / Sil) | `0.5417 / 0.6658 / 0.1553` | `0.9960 / 0.9961 / 0.5495` |
| Tamaño / Tiempo CPU (Colab) | `9.06 MB` / `8.54 ms` | `166.31 MB` / `418.95 ms` |

- **Errores observados:** los falsos negativos ocurren principalmente en perfiles marcados, lentes oscuros, cambios fuertes de iluminación o recortes parciales ruidosos del dataset. En la CNN propia aparecen falsos positivos entre personas con rasgos o iluminación parecidos (al entrenar solo con 85 identidades), mientras que en ArcFace los pares negativos más altos en 1:1 rondan `0.20–0.22` (muy por debajo del umbral `0.38`, logrando `0` falsos positivos en la prueba 1:N).

## Dataset

- **Fuente y licencia:** Pins Face Recognition (`hereisburak/pins-face-recognition` en Kaggle, 105 celebridades y `17.534` fotos, `86` a `237` por identidad, uso académico).
- **Limpieza y alineación (`1-pre-processing.ipynb`):** se filtraron archivos dañados (`0`), sin rostro (`0` tras fallback padding 40% en SCRFD), multi-rostro (`17`), caja `< 40 px` (`42`), borrosas o exposición extrema (`234`), duplicados por `dHash`/`coseno > 0.95` (`703`) y `1` imagen removida por control de fuga `train`/`eval`. Todas las caras quedaron alineadas en `112x112`.
- **Partición final (`16.537` imágenes / `105` identidades):**
  - **Closed-set (85 identidades):** `train` (`10.069`), `val_closed` (`2.157`), `test_closed` (`2.158`).
  - **Open-set (20 identidades nunca vistas):** `val_open` (`528`, 5 identidades para calibración) y `test_open` (`1.625`, 15 identidades para verificación 1:1 y rechazo `unknown`).

## Notas importantes

- Para usar `pgvector`, levanten `postgres` y definan `USE_PGVECTOR=true` en `.env`.
- Si cambian `EMBEDDING_DIM`, la tabla `embeddings` se recrea y se borran los registros previos.
- Los modelos (`*.pth`, `*.onnx`) y los datos no se versionan (ver `.gitignore`). Coloquen el modelo entrenado en `models/` y súbanlo a un link **público de solo lectura** para que los docentes puedan descargarlo.
