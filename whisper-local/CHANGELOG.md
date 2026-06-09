# Changelog

## [1.1.0] — 2026-06-05

### Added
- `whisperx_diarizer.py`: Módulo de diarización con WhisperX + pyannote-audio
  - Identificación de hablantes en la transcripción
  - Formato de salida con etiquetas `[SPEAKER_XX]`
  - Agrupación de segmentos consecutivos del mismo hablante
- **GUI**: Checkbox "Separar por hablantes (diarización)" en la interfaz gráfica
- **API**: Parámetro `diarize` en `POST /transcribe`
  - Devuelve `segments` con `speaker`, `start`, `end`
  - Guarda transcripción formateada con hablantes
- `.env`: Variables `HF_AUTH_TOKEN` y `DIARIZE_ENABLED`
- `.opencode/`: Configuración de agente AI para opencode
- `CHANGELOG.md`: Registro de cambios del proyecto

### Changed
- `api_server.py`: Refactor del endpoint `/transcribe` para soportar diarización
- `gui_app.py`: Transcripción condicional según modo (normal/diarización)
- `requirements.txt`: Dependencia opcional `whisperx` documentada

### Notes
- La diarización requiere `pip install whisperx` y token de HuggingFace
- WhisperX usa `faster-whisper` (CTranslate2) en vez de `openai-whisper`

## [1.0.0] — Versión inicial

### Added
- `transcriber.py`: Transcripción base con openai-whisper
- `api_server.py`: API REST con FastAPI (endpoints /transcribe, /webhook, /transcriptions)
- `gui_app.py`: Interfaz gráfica con CustomTkinter
- `.env`: Configuración de modelo, dispositivo y servidor
- `requirements.txt`: Dependencias del proyecto
- Directorios `input/` y `output/`
