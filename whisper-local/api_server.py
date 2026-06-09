"""
SERVIDOR API CON FASTAPI + WEBHOOKS
====================================
Servidor web que expone endpoints REST para transcribir audios
usando Whisper. Incluye soporte para webhooks, ideal para
integración con servicios externos (bots, automatizaciones, etc.).

¿Qué vas a aprender aquí?
- FastAPI: decoradores de rutas, tipos de datos, validación
- Subida de archivos con UploadFile
- Modelos Pydantic para validación de datos
- Servir archivos estáticos (las transcripciones guardadas)
- Documentación automática (/docs)

Uso:
    python api_server.py
    Luego abre http://localhost:8000/docs
"""

import os
import uuid                                # IDs únicos para cada transcripción
import urllib.request                       # Descargar archivos desde URLs
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, HttpUrl
import uvicorn

from transcriber import WhisperTranscriber


# ============================================================
# CONFIGURACIÓN DESDE .env
# ============================================================
# python-dotenv carga las variables del archivo .env
# Así podemos cambiar la configuración sin modificar el código
from dotenv import load_dotenv
load_dotenv()

MODELO = os.getenv("MODEL_SIZE", "base")
# Si DEVICE está vacío o es "auto", dejamos que WhisperTranscriber detecte automáticamente
DEVICE_CONFIG = os.getenv("DEVICE", "")
DISPOSITIVO = DEVICE_CONFIG if DEVICE_CONFIG and DEVICE_CONFIG != "auto" else None
HOST = os.getenv("API_HOST", "0.0.0.0")
PORT = int(os.getenv("API_PORT", "8000"))

# Diarización
HF_AUTH_TOKEN = os.getenv("HF_AUTH_TOKEN", "")
DIARIZE_ENABLED = os.getenv("DIARIZE_ENABLED", "false").lower() == "true"
_DIARIZER = None  # Se carga bajo demanda


# ============================================================
# INICIALIZAR TRANSCRIPTOR (una sola vez al arrancar)
# ============================================================
# El modelo se carga cuando el servidor inicia, NO en cada petición.
# Esto ahorra tiempo y memoria.
print(f"Inicializando WhisperTranscriber(modelo={MODELO}, dispositivo={DISPOSITIVO})...")
transcriber = WhisperTranscriber(model_size=MODELO, device=DISPOSITIVO)
print("Transcripción lista para recibir peticiones.")


# ============================================================
# MODELOS DE DATOS (Pydantic)
# ============================================================
# Pydantic valida automáticamente los datos que llegan por HTTP.
# Si un campo no coincide con el tipo esperado, devuelve error 422.

class WebhookPayload(BaseModel):
    """
    Estructura del JSON que espera el endpoint /webhook.

    Ejemplo de uso desde cualquier servicio externo:
    {
        "audio_url": "https://ejemplo.com/grabacion.mp3",
        "filename": "llamada_cliente.mp3",
        "language": "es",
        "callback_url": "https://mi-servicio.com/callback"
    }

    Campos:
    - audio_url:    URL pública del archivo de audio (obligatorio)
    - filename:     Nombre sugerido (opcional, por defecto "audio_webhook.wav")
    - language:     Código de idioma (opcional, por defecto "es")
    - callback_url: URL para enviar el resultado (opcional)
    """
    audio_url: str                          # URL del audio (obligatorio)
    filename: str = "audio_webhook.wav"     # Nombre del archivo (con default)
    language: str = "es"                     # Idioma (default: español)
    callback_url: str | None = None          # URL de callback (opcional)


# ============================================================
# CREAR LA APLICACIÓN FASTAPI
# ============================================================
app = FastAPI(
    title="Whisper Transcriber API",
    description="""
    API para transcripción de audio usando OpenAI Whisper.

    ## Endpoints principales:
    * **POST /transcribe** - Sube un archivo de audio y recibe su transcripción
    * **POST /webhook** - Recibe una URL de audio y la transcribe
    * **GET /transcriptions** - Lista todas las transcripciones guardadas

    ## Documentación interactiva:
    * **/docs** - Swagger UI (interfaz para probar los endpoints)
    * **/redoc** - ReDoc (documentación alternativa)
    """,
    version="1.0.0",
    contact={
        "name": "Whisper Local",
        "description": "Proyecto personal de transcripción con IA local"
    }
)


# ============================================================
# ENDPOINTS
# ============================================================

@app.get("/")
def root():
    """
    Endpoint raíz. Muestra información del servidor.

    Visitarlo en: http://localhost:8000/

    Returns:
        dict con mensaje de bienvenida y lista de endpoints disponibles
    """
    return {
        "mensaje": "🎙️ Whisper Transcriber API funcionando",
        "version": "1.0.0",
        "documentacion": "/docs",
        "endpoints": {
            "health": "GET /health",
            "transcribir_archivo": "POST /transcribe",
            "webhook": "POST /webhook",
            "listar_transcripciones": "GET /transcriptions",
            "ver_transcripcion": "GET /transcriptions/{nombre}"
        }
    }


@app.get("/health")
def health_check():
    """
    Endpoint de salud. Útil para monitores y verificar que el servidor funciona.

    Returns:
        dict con estado del servidor y configuración del modelo

    Ejemplo de respuesta:
        {
            "status": "ok",
            "modelo": "base",
            "dispositivo": "cuda",
            "cuda": true,
            "gpu": "NVIDIA GeForce RTX 3060"
        }
    """
    info = transcriber.obtener_info_modelo()

    return {
        "status": "ok",
        "timestamp": datetime.now().isoformat(),
        "modelo": info["modelo"],
        "dispositivo": info["dispositivo"],
        "cuda_disponible": info["cuda_disponible"],
        "gpu": info["nombre_gpu"]
    }


def _obtener_diarizer():
    """Crea o devuelve el transcriptor con diarización (bajo demanda)."""
    global _DIARIZER
    if _DIARIZER is None:
        from whisperx_diarizer import WhisperXDiarizer
        _DIARIZER = WhisperXDiarizer(
            model_size=MODELO,
            device=DISPOSITIVO,
            hf_token=HF_AUTH_TOKEN or None,
        )
    return _DIARIZER


@app.post("/transcribe")
async def transcribir_archivo(
    file: UploadFile = File(...),   # El archivo se recibe como UploadFile
    language: str = "es",            # Parámetro opcional en el query string
    diarize: bool = DIARIZE_ENABLED, # Separar por hablantes (requiere HF token)
):
    """
    Sube un archivo de audio y recibe su transcripción.

    Es el endpoint principal para uso interactivo.

    Args:
        file: El archivo de audio (mp3, wav, m4a, etc.)
        language: Código de idioma ISO (es, en, fr, etc.)

    Returns:
        JSON con la transcripción y metadatos

    Cómo probar desde terminal con curl:
        curl -X POST http://localhost:8000/transcribe \\
            -F "file=@tu_audio.mp3" \\
            -F "language=es"
    """
    # Leer el contenido completo del archivo subido
    # await porque la lectura es asíncrona (no bloquea el servidor)
    contenido = await file.read()

    # Validar que el archivo no esté vacío
    if not contenido:
        raise HTTPException(status_code=400, detail="El archivo está vacío")

    # Generar un ID único para esta transcripción (primeros 8 caracteres)
    trans_id = str(uuid.uuid4())[:8]

    try:
        if diarize:
            # --- Transcripción CON diarización (separación por hablantes) ---
            d = _obtener_diarizer()
            resultado = d.transcribe_bytes_with_diarization(
                contenido,
                filename=file.filename or "audio.wav",
                language=language
            )
            texto_final = d.format_with_speakers(resultado, group_same_speaker=True)
        else:
            # --- Transcripción SIN diarización (original) ---
            resultado = transcriber.transcribe_bytes(
                contenido,
                filename=file.filename or "audio.wav",
                language=language
            )
            texto_final = resultado["text"]

        # --- Guardar la transcripción en output/ ---
        nombre_txt = f"{trans_id}_{Path(file.filename or 'audio.wav').stem}.txt"
        ruta_output = Path("output") / nombre_txt

        with open(ruta_output, "w", encoding="utf-8") as f:
            f.write(texto_final)

        # Responder con la transcripción y metadatos
        respuesta = {
            "id": trans_id,
            "filename": file.filename or "audio.wav",
            "text": texto_final,
            "language": resultado.get("language", language),
            "timestamp": datetime.now().isoformat(),
            "modelo": MODELO,
            "dispositivo": DISPOSITIVO,
            "diarize": diarize,
        }

        if diarize:
            respuesta["speakers"] = resultado["speakers"]
            respuesta["speaker_list"] = resultado["speaker_list"]
            respuesta["segments"] = resultado["segments"]

        return respuesta

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/webhook")
async def webhook_receiver(payload: WebhookPayload):
    """
    Endpoint para WEBHOOKS. Recibe un JSON con una URL de audio,
    descarga el audio, lo transcribe y devuelve el resultado.

    ¿Para qué sirve?
    Puedes integrar Whisper con servicios externos que envíen
    grabaciones automáticamente, por ejemplo:
    - Un bot de Telegram que recibe notas de voz
    - Un sistema de llamadas telefónicas
    - Una automatización que procesa audios nuevos

    Ejemplo de payload:
    {
        "audio_url": "https://ejemplo.com/grabacion.mp3",
        "filename": "llamada.mp3",
        "language": "es",
        "callback_url": null
    }

    Cómo probar con curl:
        curl -X POST http://localhost:8000/webhook \\
            -H "Content-Type: application/json" \\
            -d '{"audio_url": "https://ejemplo.com/audio.mp3", "filename": "test.mp3", "language": "es"}'
    """
    # Generar ID único
    trans_id = str(uuid.uuid4())[:8]

    try:
        # --- PASO 1: Descargar el audio desde la URL ---
        # Usamos urllib.request que viene con Python (no requiere pip)
        print(f"[Webhook] Descargando audio desde: {payload.audio_url}")
        req = urllib.request.Request(
            payload.audio_url,
            headers={"User-Agent": "Whisper-Local/1.0"}
        )
        with urllib.request.urlopen(req, timeout=60) as response:
            audio_bytes = response.read()

        print(f"[Webhook] Audio descargado: {len(audio_bytes)} bytes")

        # --- PASO 2: Transcribir el audio ---
        resultado = transcriber.transcribe_bytes(
            audio_bytes,
            filename=payload.filename,
            language=payload.language
        )

        # --- PASO 3: Guardar transcripción ---
        nombre_base = Path(payload.filename).stem
        nombre_txt = f"{trans_id}_{nombre_base}.txt"
        ruta_output = Path("output") / nombre_txt

        with open(ruta_output, "w", encoding="utf-8") as f:
            f.write(resultado["text"])

        # --- PASO 4: Preparar respuesta ---
        respuesta = {
            "id": trans_id,
            "status": "completado",
            "filename": payload.filename,
            "text": resultado["text"],
            "language": resultado.get("language", payload.language),
            "timestamp": datetime.now().isoformat()
        }

        # --- PASO 5 (opcional): Enviar resultado a callback URL ---
        # Si el payload incluye una callback_url, podríamos enviarle
        # el resultado automáticamente (lo implementaremos después)
        if payload.callback_url:
            print(f"[Webhook] Callback pendiente a: {payload.callback_url}")
            respuesta["callback"] = payload.callback_url

        print(f"[Webhook] Transcripción completada: {trans_id}")
        return respuesta

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error procesando webhook: {str(e)}"
        )


@app.get("/transcriptions")
def listar_transcripciones():
    """
    Lista todas las transcripciones guardadas en la carpeta output/.

    Returns:
        dict con la lista de archivos y metadatos

    Ejemplo de respuesta:
        {
            "total": 3,
            "transcripciones": [
                {
                    "nombre": "abc123_miaudio.txt",
                    "tamano_bytes": 1234,
                    "fecha": "2026-06-04T10:30:00"
                }
            ]
        }
    """
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    transcripciones = []
    for archivo in sorted(output_dir.glob("*.txt"), reverse=True):
        # stat() contiene metadatos del archivo (tamaño, fechas, etc.)
        stats = archivo.stat()
        transcripciones.append({
            "nombre": archivo.name,
            "tamano_bytes": stats.st_size,
            "fecha_modificacion": datetime.fromtimestamp(
                stats.st_mtime
            ).isoformat()
        })

    return {
        "total": len(transcripciones),
        "transcripciones": transcripciones
    }


@app.get("/transcriptions/{filename}")
def ver_transcripcion(filename: str):
    """
    Ver el contenido de una transcripción específica.

    Args:
        filename: Nombre del archivo .txt en output/

    Returns:
        Contenido del archivo como texto plano

    Ejemplo:
        GET /transcriptions/abc123_miaudio.txt
    """
    # IMPORTANTE: Path("../") resolvería a una ruta absoluta
    # Usamos resolve() para prevenir directory traversal (seguridad)
    ruta = (Path("output") / filename).resolve()

    # Verificar que el archivo está dentro de output/ (seguridad)
    output_dir = Path("output").resolve()
    if not str(ruta).startswith(str(output_dir)):
        raise HTTPException(status_code=403, detail="Acceso denegado")

    # Verificar que existe
    if not ruta.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Transcripción '{filename}' no encontrada"
        )

    # Leer y devolver el contenido como texto plano
    contenido = ruta.read_text(encoding="utf-8")
    return PlainTextResponse(contenido)


# ============================================================
# EVENTOS DEL CICLO DE VIDA
# ============================================================

@app.on_event("startup")
def startup_event():
    """
    Se ejecuta cuando el servidor inicia.
    Prepara las carpetas necesarias.
    """
    os.makedirs("input", exist_ok=True)
    os.makedirs("output", exist_ok=True)


@app.on_event("shutdown")
def shutdown_event():
    """
    Se ejecuta cuando el servidor se detiene.
    Limpia recursos si es necesario.
    """
    pass


# ============================================================
# PUNTO DE ENTRADA
# ============================================================
if __name__ == "__main__":
    info = transcriber.obtener_info_modelo()
    gpu_text = "SI" if info["cuda_disponible"] else "NO"
    print("-" * 50)
    print("  Whisper Transcriber API")
    print("-" * 50)
    print(f"  Modelo:     {MODELO}")
    print(f"  GPU:        {gpu_text}")
    print(f"  Dispositivo: {info['dispositivo']}")
    print(f"  Puerto:     {PORT}")
    print(f"  API:        http://localhost:{PORT}/")
    print(f"  Docs:       http://localhost:{PORT}/docs")
    print("-" * 50)

    # uvicorn.run() inicia el servidor HTTP
    # reload=True recarga el servidor automáticamente cuando cambias código
    uvicorn.run(
        "api_server:app",    # Formato: "archivo:variable_app"
        host=HOST,
        port=PORT,
        reload=True          # Hot reload para desarrollo
    )
