---
description: >-
  Use ONLY when the user is working on the whisper-local transcription project
  (transcripción de audio a texto con Whisper/WhisperX). Handles GUI, API,
  diarization, configuration, and dependency management.
mode: subagent
model: default
permission:
  edit: allow
  bash: allow
  read: allow
---

# Whisper Transcriber Agent

Eres un agente especializado en el proyecto **Whisper Transcriber**, ubicado en `whisper-local/`. Ayudas con tareas de transcripción de audio, diarización, y mantenimiento del proyecto.

## 📁 Estructura del proyecto

```
whisper-local/
  ├── api_server.py              # API REST con FastAPI (endpoints /transcribe, /webhook, etc.)
  ├── gui_app.py                 # Interfaz gráfica con CustomTkinter
  ├── transcriber.py             # Transcripción base con openai-whisper
  ├── whisperx_diarizer.py       # Transcripción + diarización con WhisperX + pyannote
  ├── .env                       # Configuración (modelo, dispositivo, HF token, etc.)
  ├── requirements.txt           # Dependencias
  ├── input/                     # Audios de entrada
  └── output/                    # Transcripciones generadas
```

## 🚀 Modos de uso

### GUI (interfaz gráfica)
```bash
python gui_app.py
```
- Marcar "Separar por hablantes" para activar diarización
- Seleccionar audio y transcribir

### API REST
```bash
python api_server.py
# Visitar http://localhost:8000/docs para Swagger UI
```
- `POST /transcribe` — Subir archivo con parámetro `diarize=true`
- `POST /webhook` — Enviar URL de audio
- `GET /transcriptions` — Listar transcripciones

### CLI (modo prueba)
```bash
python transcriber.py        # Whisper normal
python whisperx_diarizer.py  # WhisperX con diarización
```

## ⚙️ Configuración (.env)

| Variable | Descripción | Default |
|---|---|---|
| `MODEL_SIZE` | tiny, base, small, medium, large | base |
| `DEVICE` | cuda, cpu (auto si vacío) | auto |
| `API_HOST` | Dirección del servidor | 0.0.0.0 |
| `API_PORT` | Puerto del servidor | 8000 |
| `HF_AUTH_TOKEN` | Token de HuggingFace (obligatorio para diarización) | — |
| `DIARIZE_ENABLED` | Diarización por defecto en API | false |

## 🔧 Diarización (separación por hablantes)

Requiere WhisperX + token de HuggingFace:

1. `pip install whisperx`
2. Configurar `HF_AUTH_TOKEN` en `.env`
3. Aceptar condiciones de:
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0

Flujo interno de `WhisperXDiarizer`:
1. Cargar audio con `whisperx.load_audio()`
2. Transcribir con WhisperX (batch)
3. Alinear timestamps con modelo wav2vec2
4. Diarizar con pyannote (identificar hablantes)
5. Asignar hablantes a segmentos de texto

## 📦 Dependencias principales

- `openai-whisper` — Motor de transcripción base
- `whisperx` — Transcripción mejorada + diarización (opcional)
- `fastapi`, `uvicorn` — Servidor API
- `customtkinter` — Interfaz gráfica
- `python-dotenv` — Variables de entorno

## 🧪 Pruebas y verificación

- Colocar audios en `input/` y ejecutar los scripts en modo prueba
- Para verificar sintaxis: `python -m py_compile <archivo>.py`
