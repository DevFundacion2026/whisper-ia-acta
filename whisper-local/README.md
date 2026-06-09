# Whisper Transcriber

Transcripción de audio a texto con IA local, usando OpenAI Whisper. Soporta identificación de hablantes (diarización) con WhisperX + pyannote-audio.

## Características

- **Transcripción local** — Whisper se ejecuta en tu máquina, sin enviar datos a la nube
- **Diarización** — Identifica quién habla y separa el diálogo por hablante
- **Interfaz gráfica** — App de escritorio con CustomTkinter
- **API REST** — Servidor FastAPI con documentación Swagger
- **Webhooks** — Transcripción desde URLs de audio
- **GPU/CPU** — Detecta automáticamente CUDA si está disponible

## Requisitos

- Python 3.10+
- PyTorch (con CUDA opcional para GPU)

## Instalación

```bash
# Clonar o copiar el proyecto
cd whisper-local

# Crear entorno virtual (recomendado)
python -m venv venv
.\venv\Scripts\Activate  # Windows

# Instalar dependencias base
pip install -r requirements.txt
```

### Para diarización (separar por hablantes)

```bash
pip install whisperx
```

Configurar token de HuggingFace en `.env` (ver sección Configuración).

## Uso

### Interfaz gráfica

```bash
python gui_app.py
```

1. Seleccionar modelo (tiny → rápido, large → preciso)
2. Marcar "Separar por hablantes" si se desea diarización
3. Seleccionar archivo de audio
4. Hacer clic en "Transcribir audio"

### API REST

```bash
python api_server.py
# Abrir http://localhost:8000/docs
```

**Transcribir archivo:**
```bash
curl -X POST http://localhost:8000/transcribe \
  -F "file=@reunion.mp3" \
  -F "language=es" \
  -F "diarize=true"
```

**Transcribir desde URL:**
```bash
curl -X POST http://localhost:8000/webhook \
  -H "Content-Type: application/json" \
  -d '{"audio_url": "https://ejemplo.com/audio.mp3", "language": "es"}'
```

**Listar transcripciones:**
```bash
curl http://localhost:8000/transcriptions
```

### CLI (modo prueba)

```bash
# Colocar audios en input/ y ejecutar:
python transcriber.py
python whisperx_diarizer.py
```

## Configuración (.env)

| Variable | Descripción | Valor por defecto |
|---|---|---|
| `MODEL_SIZE` | Tamaño del modelo: tiny, base, small, medium, large | base |
| `DEVICE` | Dispositivo: cuda, cpu (vacío = auto) | auto |
| `API_HOST` | Dirección del servidor API | 0.0.0.0 |
| `API_PORT` | Puerto del servidor API | 8000 |
| `HF_AUTH_TOKEN` | Token de HuggingFace (para diarización) | — |
| `DIARIZE_ENABLED` | Diarización activa por defecto en API | false |

### Cómo obtener el token de HuggingFace

1. Crear cuenta en [huggingface.co](https://huggingface.co)
2. Aceptar condiciones de uso de:
   - [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
   - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
3. Generar token en [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
4. Agregarlo al archivo `.env`:
   ```
   HF_AUTH_TOKEN=hf_tu_token_aqui
   ```

## Arquitectura

```
whisper-local/
  ├── api_server.py           # Servidor FastAPI
  ├── gui_app.py              # Interfaz gráfica
  ├── transcriber.py          # Transcripción base (openai-whisper)
  ├── whisperx_diarizer.py    # Transcripción con diarización (WhisperX)
  ├── .env                    # Configuración
  ├── requirements.txt        # Dependencias
  ├── input/                  # Audios de entrada
  ├── output/                 # Transcripciones generadas
  └── CHANGELOG.md            # Registro de cambios
```

### Flujo de diarización (WhisperXDiarizer)

1. **Carga** — `whisperx.load_audio()` carga el archivo
2. **Transcripción** — WhisperX transcribe con timestamps precisos
3. **Alineación** — Modelo wav2vec2 alinea palabras a nivel de frames
4. **Diarización** — pyannote identifica intervalos de cada hablante
5. **Asignación** — Cada segmento de texto se etiqueta con su hablante

## Formatos de audio soportados

MP3, WAV, M4A, OGG, FLAC, MP4, WMA (y cualquier formato que FFmpeg soporte).

## Notas

- La primera vez que se carga un modelo, Whisper descarga los pesos (~1.5GB para "base")
- WhisperX (faster-whisper) es compatible con openai-whisper; ambos pueden coexistir
- La diarización con pyannote requiere GPU para tiempos prácticos
