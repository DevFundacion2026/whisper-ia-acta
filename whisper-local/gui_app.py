"""
INTERFAZ GRÁFICA PARA WHISPER - CustomTkinter
==============================================
Aplicación de escritorio para transcribir audios usando Whisper
con una interfaz moderna y fácil de usar.

¿Qué vas a aprender aquí?
- Programación de interfaces gráficas con CustomTkinter
- Eventos y callbacks (qué pasa cuando haces clic)
- Threading (hilos) para no congelar la interfaz
- Diálogos de archivo (abrir/guardar)

Uso:
    python gui_app.py
"""

import os
import threading                         # Para ejecutar tareas en segundo plano
import customtkinter as ctk              # Interfaz moderna (wrapper de Tkinter)
from tkinter import filedialog, messagebox
from transcriber import WhisperTranscriber


class WhisperGUI:
    """
    Ventana principal de la aplicación.

    Organiza la interfaz en secciones (frames) para mantener
    el código ordenado y fácil de entender.
    """

    def __init__(self):
        """
        Constructor: configura la ventana principal y crea todos
        los elementos visuales.
        """
        # --- Configurar apariencia de CustomTkinter ---
        # Tema: "dark", "light" o "system" (sigue al sistema operativo)
        ctk.set_appearance_mode("system")
        # Esquema de color: "blue", "green", "dark-blue"
        ctk.set_default_color_theme("blue")

        # --- Ventana principal ---
        self.ventana = ctk.CTk()
        self.ventana.title("Whisper Transcriber")
        self.ventana.geometry("850x650")
        self.ventana.minsize(700, 500)

        # --- Variables de estado ---
        # Estas variables guardan el estado actual de la aplicación
        self.ruta_audio = None             # Ruta del archivo seleccionado
        self.transcriber = None            # Instancia de WhisperTranscriber
        self.transcripcion_actual = None   # Texto transcrito

        # Construir la interfaz visual
        self._construir_interfaz()

    # ------------------------------------------------------------------
    # CONSTRUCCIÓN DE LA INTERFAZ
    # ------------------------------------------------------------------

    def _construir_interfaz(self):
        """
        Crea todos los elementos visuales organizados en secciones (frames).

        Cada FRAME es un contenedor rectangular que agrupa elementos
        relacionados. Es como dividir una página en secciones.
        """

        # === FRAME 1: TÍTULO ===
        frame_titulo = ctk.CTkFrame(self.ventana)
        frame_titulo.pack(pady=(15, 5), padx=20, fill="x")

        ctk.CTkLabel(
            frame_titulo,
            text="🎙️ Whisper Transcriber",
            font=ctk.CTkFont(size=26, weight="bold")
        ).pack(pady=(10, 0))

        ctk.CTkLabel(
            frame_titulo,
            text="Convierte tus audios a texto con IA local",
            font=ctk.CTkFont(size=14),
            text_color="gray"
        ).pack(pady=(0, 10))

        # === FRAME 2: CONFIGURACIÓN DEL MODELO ===
        frame_config = ctk.CTkFrame(self.ventana)
        frame_config.pack(pady=8, padx=20, fill="x")

        ctk.CTkLabel(
            frame_config,
            text="⚙️ Configuración",
            font=ctk.CTkFont(size=16, weight="bold")
        ).pack(anchor="w", padx=15, pady=(10, 5))

        # --- Fila: selector de modelo ---
        fila_modelo = ctk.CTkFrame(frame_config, fg_color="transparent")
        fila_modelo.pack(fill="x", padx=15, pady=5)

        ctk.CTkLabel(fila_modelo, text="Modelo Whisper:", width=120).pack(side="left")

        self.modelo_var = ctk.StringVar(value="base")
        self.modelo_menu = ctk.CTkOptionMenu(
            fila_modelo,
            values=["tiny", "base", "small", "medium", "large"],
            variable=self.modelo_var,
            width=130
        )
        self.modelo_menu.pack(side="left", padx=5)

        ctk.CTkLabel(
            fila_modelo,
            text="( tiny → rápido | large → preciso )",
            font=ctk.CTkFont(size=11),
            text_color="gray"
        ).pack(side="left", padx=10)

        # --- Fila: opciones de diarización ---
        fila_diarizar = ctk.CTkFrame(frame_config, fg_color="transparent")
        fila_diarizar.pack(fill="x", padx=15, pady=(0, 10))

        self.diarizar_var = ctk.BooleanVar(value=False)
        self.diarizar_check = ctk.CTkCheckBox(
            fila_diarizar,
            text="Separar por hablantes (diarización)",
            variable=self.diarizar_var,
            onvalue=True,
            offvalue=False,
        )
        self.diarizar_check.pack(side="left", padx=5)

        # === FRAME 3: SELECCIÓN DE ARCHIVO ===
        frame_archivo = ctk.CTkFrame(self.ventana)
        frame_archivo.pack(pady=8, padx=20, fill="x")

        ctk.CTkLabel(
            frame_archivo,
            text="📁 Archivo de audio",
            font=ctk.CTkFont(size=16, weight="bold")
        ).pack(anchor="w", padx=15, pady=(10, 5))

        fila_archivo = ctk.CTkFrame(frame_archivo, fg_color="transparent")
        fila_archivo.pack(fill="x", padx=15, pady=5)

        # Label que muestra el nombre del archivo seleccionado
        self.ruta_label = ctk.CTkLabel(
            fila_archivo,
            text="Ningún archivo seleccionado",
            anchor="w",
            fg_color=("#e0e0e0", "#2b2b2b"),  # (color claro, color oscuro)
            corner_radius=6,
            height=35
        )
        self.ruta_label.pack(side="left", fill="x", expand=True, padx=(0, 10))

        # Botón para abrir el diálogo de selección de archivo
        self.btn_seleccionar = ctk.CTkButton(
            fila_archivo,
            text="Seleccionar audio",
            command=self._seleccionar_archivo,
            width=150,
            height=35
        )
        self.btn_seleccionar.pack(side="right")

        # === FRAME 4: BOTONES DE ACCIÓN ===
        frame_acciones = ctk.CTkFrame(self.ventana)
        frame_acciones.pack(pady=8, padx=20, fill="x")

        # Botón TRANSCRIBIR - principal
        self.btn_transcribir = ctk.CTkButton(
            frame_acciones,
            text="▶️ Transcribir audio",
            command=self._transcribir,
            height=42,
            font=ctk.CTkFont(size=15, weight="bold"),
            state="disabled",  # Deshabilitado hasta que haya un archivo
            fg_color="#2d7c3f",     # Verde para acción principal
            hover_color="#236b33"
        )
        self.btn_transcribir.pack(side="left", padx=10, pady=12, expand=True, fill="x")

        # Botón GUARDAR
        self.btn_guardar = ctk.CTkButton(
            frame_acciones,
            text="💾 Guardar transcripción",
            command=self._guardar_transcripcion,
            height=42,
            font=ctk.CTkFont(size=14),
            state="disabled"  # Deshabilitado hasta que haya transcripción
        )
        self.btn_guardar.pack(side="right", padx=10, pady=12)

        # Botón LIMPIAR
        self.btn_limpiar = ctk.CTkButton(
            frame_acciones,
            text="🗑️ Limpiar",
            command=self._limpiar,
            height=42,
            font=ctk.CTkFont(size=14),
            state="normal"
        )
        self.btn_limpiar.pack(side="right", padx=(0, 5), pady=12)

        # === FRAME 5: RESULTADO (TRANSCRIPCIÓN) ===
        # Este frame ocupa el espacio restante con expand=True
        frame_resultado = ctk.CTkFrame(self.ventana)
        frame_resultado.pack(pady=8, padx=20, fill="both", expand=True)

        ctk.CTkLabel(
            frame_resultado,
            text="📝 Transcripción",
            font=ctk.CTkFont(size=16, weight="bold")
        ).pack(anchor="w", padx=15, pady=(10, 5))

        # Área de texto para mostrar la transcripción
        # wrap="word": salta de línea en palabras completas (no en medio)
        self.texto_resultado = ctk.CTkTextbox(
            frame_resultado,
            wrap="word",
            font=ctk.CTkFont(size=13),
            corner_radius=8
        )
        self.texto_resultado.pack(padx=15, pady=(0, 15), fill="both", expand=True)

        # === BARRA DE ESTADO (parte inferior) ===
        self.barra_estado = ctk.CTkLabel(
            self.ventana,
            text="💡 Listo. Selecciona un archivo de audio para empezar.",
            anchor="w",
            fg_color=("#d0d0d0", "#2a2a2a"),
            corner_radius=0,
            height=28
        )
        self.barra_estado.pack(side="bottom", fill="x")

    # ------------------------------------------------------------------
    # MANEJADORES DE EVENTOS (callbacks)
    # ------------------------------------------------------------------

    def _seleccionar_archivo(self):
        """
        Se ejecuta cuando el usuario hace clic en "Seleccionar audio".
        Abre el diálogo nativo del sistema operativo para elegir un archivo.

        filedialog.askopenfilename() es de Tkinter y abre el explorador
        de archivos del sistema.
        """
        # Diálogo de apertura de archivo
        # filetypes filtra los formatos que se muestran
        archivo = filedialog.askopenfilename(
            title="Seleccionar archivo de audio",
            filetypes=[
                ("Archivos de audio", "*.mp3 *.wav *.m4a *.ogg *.flac *.mp4 *.wma"),
                ("Todos los archivos", "*.*")
            ]
        )

        # Si el usuario seleccionó un archivo (no canceló)
        if archivo:
            self.ruta_audio = archivo
            nombre = os.path.basename(archivo)       # Solo el nombre, no la ruta completa
            self.ruta_label.configure(text=nombre)    # Mostrar nombre en la interfaz
            self.btn_transcribir.configure(state="normal")  # Habilitar botón transcribir
            self._actualizar_estado(f"Archivo seleccionado: {nombre}")

    def _transcribir(self):
        """
        Se ejecuta cuando el usuario hace clic en "Transcribir audio".

        IMPORTANTE: La transcripción se ejecuta en un HILO (thread) separado.
        ¿Por qué? Porque si la ejecutamos en el hilo principal, la interfaz
        se congelaría hasta que termine. Con un hilo separado, la interfaz
        sigue respondiendo mientras Whisper trabaja.
        """
        if not self.ruta_audio:
            return

        # --- Deshabilitar botones durante la transcripción ---
        # Para evitar que el usuario haga clic varias veces
        self.btn_transcribir.configure(state="disabled", text="⏳ Transcribiendo...")
        self.btn_seleccionar.configure(state="disabled")
        self.btn_guardar.configure(state="disabled")

        # Limpiar resultado anterior
        self.texto_resultado.delete("1.0", "end")
        self._actualizar_estado("Transcribiendo... esto puede tomar unos segundos...")

        # --- Crear y lanzar un hilo para la transcripción ---
        # daemon=True significa que el hilo se cierra cuando la app se cierra
        hilo = threading.Thread(target=self._ejecutar_transcripcion, daemon=True)
        hilo.start()

    def _ejecutar_transcripcion(self):
        """
        Ejecuta la transcripción real. Corre en un HILO SEPARADO.

        Como está en otro hilo, NO podemos tocar la interfaz directamente
        (los widgets de Tkinter no son "thread-safe").
        Para actualizar la interfaz desde otro hilo, usamos:
            self.ventana.after(0, metodo)
        Esto programa un método para que se ejecute en el hilo principal.
        """
        try:
            modelo = self.modelo_var.get()
            usar_diarizacion = self.diarizar_var.get()

            if usar_diarizacion:
                try:
                    from whisperx_diarizer import WhisperXDiarizer
                except ImportError:
                    raise ImportError(
                        "WhisperX no está instalado.\n"
                        "Ejecuta: pip install whisperx"
                    )

                from dotenv import load_dotenv
                load_dotenv()
                hf_token = os.getenv("HF_AUTH_TOKEN", "")

                if not hf_token:
                    raise ValueError(
                        "HF_AUTH_TOKEN no configurado.\n"
                        "1. Crea cuenta en https://huggingface.co\n"
                        "2. Acepta condiciones de pyannote/speaker-diarization-3.1\n"
                        "3. Pon el token en el archivo .env"
                    )

                recargar = not isinstance(self.transcriber, WhisperXDiarizer)
                recargar = recargar or self.transcriber.model_size != modelo
                recargar = recargar or self.transcriber.hf_token != hf_token

                if recargar:
                    self.transcriber = WhisperXDiarizer(
                        model_size=modelo, hf_token=hf_token or None
                    )

                resultado = self.transcriber.transcribe_with_diarization(self.ruta_audio)
                self.transcripcion_actual = self.transcriber.format_with_speakers(
                    resultado, group_same_speaker=True
                )
            else:
                recargar = not isinstance(self.transcriber, WhisperTranscriber)
                recargar = recargar or self.transcriber.model_size != modelo

                if recargar:
                    self.transcriber = WhisperTranscriber(model_size=modelo)

                resultado = self.transcriber.transcribe_file(self.ruta_audio)
                self.transcripcion_actual = resultado["text"]

            self.ventana.after(0, self._mostrar_resultado)

        except Exception as e:
            self.ventana.after(0, lambda: self._mostrar_error(str(e)))

    def _mostrar_resultado(self):
        """
        Muestra la transcripción en el área de texto.
        Se ejecuta en el hilo principal (llamado via ventana.after()).
        """
        self.texto_resultado.delete("1.0", "end")
        self.texto_resultado.insert("1.0", self.transcripcion_actual)

        # Re-habilitar botones
        self.btn_transcribir.configure(state="normal", text="▶️ Transcribir audio")
        self.btn_seleccionar.configure(state="normal")
        self.btn_guardar.configure(state="normal")

        # Mostrar estadísticas
        caracteres = len(self.transcripcion_actual)
        palabras = len(self.transcripcion_actual.split())
        self._actualizar_estado(
            f"Transcripción completada. {caracteres} caracteres, ~{palabras} palabras."
        )

    def _mostrar_error(self, mensaje):
        """
        Muestra un error en la interfaz.
        """
        self.texto_resultado.delete("1.0", "end")
        self.texto_resultado.insert("1.0", f"❌ ERROR:\n\n{mensaje}")

        self.btn_transcribir.configure(state="normal", text="▶️ Transcribir audio")
        self.btn_seleccionar.configure(state="normal")
        self._actualizar_estado(f"Error: {mensaje}")

        # Ventana emergente con el error
        messagebox.showerror("Error de transcripción", mensaje)

    def _guardar_transcripcion(self):
        """
        Guarda la transcripción en un archivo .txt.
        """
        if not self.transcripcion_actual:
            return

        # Nombre sugerido basado en el archivo original
        nombre_base = os.path.splitext(os.path.basename(self.ruta_audio))[0]
        nombre_sugerido = f"{nombre_base}_transcripcion.txt"

        # Diálogo de guardado
        archivo = filedialog.asksaveasfilename(
            title="Guardar transcripción",
            initialdir=os.path.abspath("output"),
            initialfile=nombre_sugerido,
            defaultextension=".txt",
            filetypes=[("Archivo de texto", "*.txt")]
        )

        if archivo:
            with open(archivo, "w", encoding="utf-8") as f:
                f.write(self.transcripcion_actual)
            self._actualizar_estado(f"Transcripción guardada en: {archivo}")

    def _limpiar(self):
        """
        Limpia la interfaz para empezar de nuevo.
        """
        self.ruta_audio = None
        self.transcripcion_actual = None
        self.ruta_label.configure(text="Ningún archivo seleccionado")
        self.texto_resultado.delete("1.0", "end")
        self.btn_transcribir.configure(state="disabled")
        self.btn_guardar.configure(state="disabled")
        self._actualizar_estado("Interfaz limpiada. Selecciona un nuevo archivo.")

    def _actualizar_estado(self, mensaje):
        """Actualiza el texto en la barra de estado inferior."""
        self.barra_estado.configure(text=mensaje)

    # ------------------------------------------------------------------
    # INICIAR LA APLICACIÓN
    # ------------------------------------------------------------------

    def iniciar(self):
        """
        Inicia el bucle principal de la aplicación.

        mainloop() es el corazón de cualquier app Tkinter.
        Se queda ejecutando un bucle infinito esperando eventos
        (clics, teclas, etc.) y actualizando la interfaz.
        La ventana se cierra cuando el usuario hace clic en la X.
        """
        self.ventana.mainloop()


# ===================================================================
# PUNTO DE ENTRADA
# ===================================================================
# Esto se ejecuta cuando haces: python gui_app.py

if __name__ == "__main__":
    # Asegurar que la carpeta output existe para guardar transcripciones
    os.makedirs("output", exist_ok=True)

    print("Iniciando Whisper Transcriber GUI...")
    app = WhisperGUI()
    app.iniciar()
