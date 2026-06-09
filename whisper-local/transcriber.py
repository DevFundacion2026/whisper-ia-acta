"""
MÓDULO DE TRANSCRIPCIÓN CON WHISPER
=====================================
Este es el módulo principal del proyecto. Contiene la clase WhisperTranscriber
que encapsula toda la lógica para convertir audio a texto usando OpenAI Whisper.

¿Qué vas a aprender aquí?
- POO en Python: clases, __init__, métodos
- Manejo de GPU vs CPU con PyTorch
- Archivos temporales y limpieza de recursos

Uso básico:
    from transcriber import WhisperTranscriber

    t = WhisperTranscriber(model_size="base")
    resultado = t.transcribe_file("mi_audio.mp3")
    print(resultado["text"])
"""

import os
import tempfile                         # Para crear archivos temporales (webhooks)
import whisper                           # OpenAI Whisper - el motor de transcripción
import torch                             # PyTorch - para detectar GPU


class WhisperTranscriber:
    """
    Clase principal para transcripción de audio a texto.

    Encapsula la carga del modelo Whisper y ofrece métodos para
    transcribir desde archivos o desde bytes en memoria.

    Atributos:
        model_size (str): Tamaño del modelo (tiny, base, small, medium, large)
        device (str): Dispositivo donde corre el modelo ("cuda" o "cpu")
        model: Instancia del modelo Whisper cargado en memoria
    """

    # Lista de modelos disponibles. Es un atributo de clase (compartido por todas las instancias)
    MODELOS_DISPONIBLES = ["tiny", "base", "small", "medium", "large"]

    def __init__(self, model_size="base", device=None):
        """
        Constructor: prepara el transcriptor y carga el modelo Whisper.

        Args:
            model_size: Tamaño del modelo. "base" es ideal para empezar.
            device: "cuda" (GPU NVIDIA) o "cpu". Si None, se detecta automático.

        NOTA: La primera vez que cargues un modelo, Whisper descargará
        los pesos (~1.5GB para "base") y los guardará en caché.
        Las siguientes veces será instantáneo.
        """
        self.model_size = model_size

        # --- Detectar dispositivo automáticamente ---
        # torch.cuda.is_available() verifica si hay GPU NVIDIA con CUDA
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"[Whisper] Cargando modelo '{model_size}' en {self.device}...")
        print(f"[Whisper] Esto puede tomar unos segundos la primera vez...")

        # whisper.load_model descarga el modelo si no está en caché
        # Luego lo carga en la memoria (GPU o CPU según device)
        self.model = whisper.load_model(model_size, device=self.device)

        print(f"[Whisper] Modelo '{model_size}' listo para usar.")

    # ------------------------------------------------------------------
    # MÉTODO PRINCIPAL: transcribe archivos de audio
    # ------------------------------------------------------------------

    def transcribe_file(self, audio_path, language="es", **kwargs):
        """
        Transcribe un archivo de audio a texto.

        Este es el método principal. Whisper acepta:
        - MP3, WAV, M4A, OGG, FLAC, MP4, etc.

        Args:
            audio_path: Ruta al archivo de audio
            language: Código ISO de idioma ("es" para español, "en" para inglés)
            **kwargs: Argumentos adicionales para whisper.transcribe()
                      Por ejemplo: temperature=0.0, verbose=True

        Returns:
            dict con las llaves:
            - "text":     Texto completo transcrito (str)
            - "segments": Lista de segmentos con timestamps
            - "language": Idioma detectado/usado

        Ejemplo:
            >>> t = WhisperTranscriber()
            >>> r = t.transcribe_file("audio.mp3")
            >>> print(r["text"])
        """
        # Validar que el archivo existe (buena práctica)
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"El archivo no existe: {audio_path}")

        print(f"[Whisper] Transcribiendo: {os.path.basename(audio_path)}")

        # Aquí ocurre la magia: Whisper procesa el audio con una red neuronal
        # y devuelve el texto transcrito con timestamps
        resultado = self.model.transcribe(
            audio_path,
            language=language,   # Forzar idioma (mejora precisión)
            **kwargs             # Pasar argumentos adicionales si los hay
        )

        print(f"[Whisper] Transcripción completada.")
        return resultado

    # ------------------------------------------------------------------
    # MÉTODO PARA BYTES: útil para webhooks y API
    # ------------------------------------------------------------------

    def transcribe_bytes(self, audio_bytes, filename="audio.wav", language="es", **kwargs):
        """
        Transcribe audio desde bytes en memoria.

        ¿Para qué sirve esto?
        Cuando recibes un audio por webhook o por la API web,
        el archivo viene en memoria (bytes), no en disco.
        Este método guarda temporalmente los bytes, los transcribe
        y luego elimina el archivo temporal.

        Args:
            audio_bytes: Contenido del archivo en bytes
            filename: Nombre original (para detectar la extensión)
            language: Código de idioma

        Returns:
            Mismo formato que transcribe_file()
        """
        # --- Crear archivo temporal ---
        # tempfile.NamedTemporaryFile crea un archivo único en /tmp
        # delete=False evita que se borre al cerrarlo (necesitamos la ruta)
        # suffix usa la extensión del archivo original (ej: .mp3)
        ext = os.path.splitext(filename)[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(audio_bytes)                               # Escribir bytes al temporal
            tmp_path = tmp.name                                  # Guardar la ruta

        try:
            # Transcribir el archivo temporal
            resultado = self.transcribe_file(tmp_path, language=language, **kwargs)
        finally:
            # Este bloque SIEMPRE se ejecuta, incluso si hay error
            # Limpieza: eliminar el archivo temporal
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        return resultado

    # ------------------------------------------------------------------
    # MÉTODO DE INFORMACIÓN
    # ------------------------------------------------------------------

    def obtener_info_modelo(self):
        """
        Devuelve información útil sobre el modelo y el dispositivo.

        Útil para mostrar en la GUI o en el endpoint /health de la API.
        """
        info = {
            "modelo": self.model_size,
            "dispositivo": self.device,
            "cuda_disponible": torch.cuda.is_available(),
        }
        # Solo agregar nombre de GPU si CUDA está disponible
        if torch.cuda.is_available():
            info["nombre_gpu"] = torch.cuda.get_device_name(0)
        else:
            info["nombre_gpu"] = None

        return info

    def __str__(self):
        """Representación en texto del objeto (útil para print())."""
        return f"WhisperTranscriber(modelo={self.model_size}, dispositivo={self.device})"


# ===================================================================
# BLOQUE DE PRUEBA
# ===================================================================
# Este bloque SOLO se ejecuta cuando corres este archivo directamente:
#     python transcriber.py
# Si importas este módulo desde otro archivo, esto NO se ejecuta.
# Así funciona la variable __name__ en Python.

if __name__ == "__main__":
    print("=" * 60)
    print("WHISPER TRANSCRIBER - MODO DE PRUEBA")
    print("=" * 60)

    # 1. Crear transcriptor (carga el modelo)
    t = WhisperTranscriber(model_size="base")

    # 2. Mostrar información del sistema
    info = t.obtener_info_modelo()
    print(f"\nGPU disponible: {info['cuda_disponible']}")
    if info["nombre_gpu"]:
        print(f"GPU detectada: {info['nombre_gpu']}")

    # 3. Buscar audios en la carpeta input/
    import glob
    audios = glob.glob("input/*")

    if audios:
        print(f"\nAudios encontrados: {len(audios)}")
        for i, audio in enumerate(audios, 1):
            print(f"\n[{i}] --- {os.path.basename(audio)} ---")
            try:
                resultado = t.transcribe_file(audio)
                # Mostrar solo los primeros 300 caracteres como vista previa
                texto = resultado["text"]
                print(f"Texto ({len(texto)} chars):")
                print(texto[:300] + ("..." if len(texto) > 300 else ""))
            except Exception as e:
                print(f"Error al transcribir: {e}")
    else:
        print("\nNo se encontraron audios en la carpeta 'input/'")
        print("Coloca archivos de audio (.mp3, .wav, .m4a) en input/")
        print("y ejecuta: python transcriber.py")
