"""
MÓDULO DE DIARIZACIÓN CON WHISPERX
====================================
Extiende Whisper con identificación de hablantes (quién dijo qué).

Usa WhisperX para transcripción + pyannote-audio para diarización.

Requisitos:
    pip install whisperx

    Además, necesitas un token de HuggingFace:
    1. Crear cuenta en https://huggingface.co
    2. Aceptar condiciones de:
       - https://huggingface.co/pyannote/speaker-diarization-3.1
       - https://huggingface.co/pyannote/segmentation-3.0
    3. Generar token: https://huggingface.co/settings/tokens
    4. Ponerlo en .env: HF_AUTH_TOKEN=hf_...
"""

import os
import tempfile


class WhisperXDiarizer:
    """
    Transcripción con diarización (separación por hablantes).

    Usa WhisperX para mejores timestamps y pyannote-audio
    para identificar quién habla en cada segmento.

    Atributos:
        model_size (str): Tamaño del modelo Whisper
        device (str): "cuda" o "cpu"
        hf_token (str): Token de HuggingFace para pyannote
        batch_size (int): Tamaño de lote para transcripción
    """

    def __init__(self, model_size="base", device=None, hf_token=None, batch_size=16):
        import torch
        import whisperx as wx

        self.model_size = model_size
        self.batch_size = batch_size

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.hf_token = hf_token

        compute_type = "float16" if self.device == "cuda" else "int8"
        print(f"[WhisperX] Cargando modelo '{model_size}' en {self.device} ({compute_type})...")
        self.model = wx.load_model(model_size, device=self.device, compute_type=compute_type)

        self.align_model = None
        self.metadata = None
        self.diarize_model = None
        self._language_cached = None

        print(f"[WhisperX] Modelo '{model_size}' listo para usar.")

    def _load_align_model(self, language, audio):
        import whisperx as wx
        if self._language_cached != language:
            print(f"[WhisperX] Cargando modelo de alineación para '{language}'...")
            self.align_model, self.metadata = wx.load_align_model(
                language_code=language, device=self.device
            )
            self._language_cached = language

    def _load_diarize_model(self):
        import whisperx as wx
        if self.diarize_model is None:
            if not self.hf_token:
                raise ValueError(
                    "Se requiere HF_AUTH_TOKEN para diarización. "
                    "Configúralo en el archivo .env"
                )
            print("[WhisperX] Cargando modelo de diarización (pyannote)...")
            self.diarize_model = wx.DiarizationPipeline(
                use_auth_token=self.hf_token, device=self.device
            )

    def transcribe_with_diarization(self, audio_path, language="es"):
        """
        Transcribe un audio e identifica quién habla en cada segmento.

        Args:
            audio_path: Ruta al archivo de audio
            language: Código de idioma ISO

        Returns:
            dict con:
            - "text": Texto completo sin etiquetas
            - "segments": Lista de segmentos con speaker, start, end, text
            - "language": Idioma detectado
            - "speakers": Número de hablantes detectados
            - "speaker_list": Lista de hablantes
        """
        import whisperx as wx

        print(f"[WhisperX] Cargando audio: {os.path.basename(audio_path)}")
        audio = wx.load_audio(audio_path)

        print(f"[WhisperX] Transcribiendo...")
        result = self.model.transcribe(audio, batch_size=self.batch_size, language=language)
        detected_lang = result.get("language", language)

        self._load_align_model(detected_lang, audio)
        print(f"[WhisperX] Alineando timestamps...")
        result = wx.align(
            result["segments"],
            self.align_model,
            self.metadata,
            audio,
            self.device,
            return_char_alignments=False,
        )

        self._load_diarize_model()
        print(f"[WhisperX] Identificando hablantes...")
        diarize_segments = self.diarize_model(audio)
        result = wx.assign_word_speakers(diarize_segments, result)

        speakers_set = set()
        output_segments = []
        for seg in result["segments"]:
            speaker = seg.get("speaker", "UNKNOWN")
            speakers_set.add(speaker)
            output_segments.append({
                "start": round(seg["start"], 2),
                "end": round(seg["end"], 2),
                "speaker": speaker,
                "text": seg["text"].strip(),
            })

        return {
            "text": result.get("text", "").strip(),
            "segments": output_segments,
            "language": detected_lang,
            "speakers": len(speakers_set),
            "speaker_list": sorted(speakers_set),
        }

    def transcribe_bytes_with_diarization(self, audio_bytes, filename="audio.wav", language="es"):
        """
        Transcribe desde bytes con diarización.

        Args:
            audio_bytes: Contenido del archivo en bytes
            filename: Nombre original (para detectar extensión)
            language: Código de idioma

        Returns:
            Mismo formato que transcribe_with_diarization()
        """
        ext = os.path.splitext(filename)[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            return self.transcribe_with_diarization(tmp_path, language=language)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    @staticmethod
    def format_with_speakers(result, group_same_speaker=True):
        """
        Convierte el resultado a texto legible con etiquetas de hablante.

        Args:
            result: Resultado de transcribe_with_diarization()
            group_same_speaker: Si True, agrupa segmentos consecutivos
                                del mismo hablante

        Returns:
            str: Texto formateado con [HABLANTE]: texto
        """
        if not result.get("segments"):
            return result.get("text", "")

        if not group_same_speaker:
            lines = []
            for seg in result["segments"]:
                ts = f"[{seg['start']:.1f}s-{seg['end']:.1f}s]"
                lines.append(f"[{seg['speaker']}] {ts} {seg['text']}")
            return "\n".join(lines)

        grouped = []
        current_speaker = None
        current_text = []

        for seg in result["segments"]:
            speaker = seg["speaker"]
            if speaker == current_speaker:
                current_text.append(seg["text"])
            else:
                if current_speaker is not None and current_text:
                    grouped.append({
                        "speaker": current_speaker,
                        "text": " ".join(current_text),
                        "start": seg["start"],
                    })
                current_speaker = speaker
                current_text = [seg["text"]]

        if current_speaker is not None and current_text:
            grouped.append({
                "speaker": current_speaker,
                "text": " ".join(current_text),
            })

        lines = [f"[{g['speaker']}] {g['text']}" for g in grouped]
        return "\n\n".join(lines)

    def obtener_info_modelo(self):
        import torch
        info = {
            "modelo": self.model_size,
            "dispositivo": self.device,
            "cuda_disponible": torch.cuda.is_available(),
            "diarizacion": bool(self.hf_token),
        }
        if torch.cuda.is_available():
            info["nombre_gpu"] = torch.cuda.get_device_name(0)
        else:
            info["nombre_gpu"] = None
        return info


if __name__ == "__main__":
    print("=" * 60)
    print("WHISPERX DIARIZER - MODO DE PRUEBA")
    print("=" * 60)

    import glob

    hf_token = os.getenv("HF_AUTH_TOKEN")
    t = WhisperXDiarizer(model_size="base", hf_token=hf_token)

    info = t.obtener_info_modelo()
    print(f"\nGPU disponible: {info['cuda_disponible']}")
    print(f"Diarización: {info['diarizacion']}")
    if info["nombre_gpu"]:
        print(f"GPU detectada: {info['nombre_gpu']}")

    audios = glob.glob("input/*")
    if audios:
        print(f"\nAudios encontrados: {len(audios)}")
        for i, audio in enumerate(audios, 1):
            print(f"\n[{i}] --- {os.path.basename(audio)} ---")
            try:
                resultado = t.transcribe_with_diarization(audio)
                formateado = t.format_with_speakers(resultado)
                print(f"Hablantes: {resultado['speaker_list']}")
                print(f"Texto ({len(resultado['text'])} chars):")
                print(formateado[:500] + ("..." if len(formateado) > 500 else ""))
            except Exception as e:
                print(f"Error: {e}")
    else:
        print("\nNo se encontraron audios en la carpeta 'input/'")
