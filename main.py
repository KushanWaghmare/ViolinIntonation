import sounddevice as sd
import numpy as np
import torch
import torchcrepe
import math
import tkinter as tk
from tkinter import messagebox
import queue
import threading
import time
import scipy.signal

# Constants
# We will query the device for its actual preferred sample rate
MODEL_SAMPLE_RATE = 16000
BUFFER_SIZE = 4096  # Increased context for better ML stability
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

class IntonationApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Violin ML Intonation Corrector")
        self.root.geometry("450x500")
        self.root.configure(bg="#2c3e50")

        self.audio_queue = queue.Queue(maxsize=10)
        self.gui_queue = queue.Queue()
        self.is_running = True
        
        # Get actual device sample rate
        self.input_info = sd.query_devices(kind='input')
        self.input_sr = int(self.input_info['default_samplerate'])
        print(f"Hardware Sample Rate: {self.input_sr} Hz")
        
        # ML Device - Force CPU
        self.device = 'cpu'
        
        self.setup_ui()
        
        # Start ML Worker Thread
        self.ml_thread = threading.Thread(target=self.ml_worker, daemon=True)
        self.ml_thread.start()

        self.start_audio()
        self.update_gui()

    def setup_ui(self):
        # Header
        tk.Label(self.root, text="Violin Tuner", font=("Helvetica", 24, "bold"), fg="#3498db", bg="#2c3e50").pack(pady=20)

        # Feedback Section
        self.note_label = tk.Label(self.root, text="--", font=("Helvetica", 100, "bold"), fg="#ecf0f1", bg="#2c3e50")
        self.note_label.pack()

        self.freq_label = tk.Label(self.root, text="0.00 Hz", font=("Helvetica", 16), fg="#bdc3c7", bg="#2c3e50")
        self.freq_label.pack()

        # Meters
        tk.Label(self.root, text="Confidence", fg="#7f8c8d", bg="#2c3e50", font=("Helvetica", 10)).pack(pady=(20,0))
        self.conf_canvas = tk.Canvas(self.root, height=10, bg="#34495e", highlightthickness=0)
        self.conf_canvas.pack(fill=tk.X, padx=80, pady=5)
        self.conf_bar = self.conf_canvas.create_rectangle(0, 0, 0, 10, fill="#3498db", outline="")

        tk.Label(self.root, text="Input Level", fg="#7f8c8d", bg="#2c3e50", font=("Helvetica", 10)).pack()
        self.vol_canvas = tk.Canvas(self.root, height=10, bg="#34495e", highlightthickness=0)
        self.vol_canvas.pack(fill=tk.X, padx=80, pady=5)
        self.vol_bar = self.vol_canvas.create_rectangle(0, 0, 0, 10, fill="#2ecc71", outline="")

        # Tuner Bar
        self.canvas = tk.Canvas(self.root, height=50, bg="#34495e", highlightthickness=0)
        self.canvas.pack(fill=tk.X, padx=40, pady=30)
        self.center_line = None
        self.cents_indicator = self.canvas.create_rectangle(0, 0, 0, 0, fill="#27ae60", outline="")

        self.status_label = tk.Label(self.root, text="Listening...", font=("Helvetica", 12, "italic"), fg="#95a5a6", bg="#2c3e50")
        self.status_label.pack(side=tk.BOTTOM, pady=10)

    def start_audio(self):
        try:
            self.stream = sd.InputStream(
                channels=1,
                samplerate=self.input_sr,
                blocksize=BUFFER_SIZE,
                callback=self.audio_callback
            )
            self.stream.start()
        except Exception as e:
            self.status_label.config(text=f"Mic Error: {str(e)[:25]}", fg="#e74c3c")

    def audio_callback(self, indata, frames, time, status):
        rms = np.sqrt(np.mean(indata**2))
        self.gui_queue.put(("raw_vol", rms))
        try:
            self.audio_queue.put_nowait(indata.copy())
        except queue.Full:
            pass

    def ml_worker(self):
        while self.is_running:
            try:
                # Always grab the latest audio to avoid lag
                audio_data = None
                while not self.audio_queue.empty():
                    audio_data = self.audio_queue.get_nowait().flatten()
                
                if audio_data is None:
                    time.sleep(0.01)
                    continue

                if np.max(np.abs(audio_data)) < 0.005:
                    self.gui_queue.put(("conf", 0.0))
                    self.gui_queue.put(("pitch", None))
                    continue

                # PRE-PROCESSING: Remove DC offset and Normalize
                audio_data = audio_data - np.mean(audio_data)
                max_val = np.max(np.abs(audio_data))
                if max_val > 0:
                    audio_data = audio_data / max_val

                # QUALITY RESAMPLING
                audio_resampled = scipy.signal.resample_poly(audio_data, MODEL_SAMPLE_RATE, self.input_sr)
                
                # LOW-PASS FILTER (Helpful for G3): 
                # Violins have strong harmonics; suppressing frequencies above 1000Hz 
                # helps the model lock onto the G3 fundamental (196Hz).
                sos = scipy.signal.butter(10, 1000, 'lp', fs=MODEL_SAMPLE_RATE, output='sos')
                audio_filtered = scipy.signal.sosfilt(sos, audio_resampled)
                
                audio_tensor = torch.from_numpy(audio_filtered).float().unsqueeze(0)
                
                # Use 'full' model with a larger hop_length (512) to keep CPU usage low
                # while maintaining high accuracy for the G string.
                pitch, periodicity = torchcrepe.predict(
                    audio_tensor, MODEL_SAMPLE_RATE, hop_length=512,
                    fmin=100, fmax=2000, model='full', device=self.device,
                    batch_size=None, return_periodicity=True,
                    decoder=torchcrepe.decode.viterbi
                )
                
                conf = torch.mean(periodicity).item()
                f0 = torch.median(pitch).item()
                
                self.gui_queue.put(("conf", conf))
                if conf > 0.45:
                    self.gui_queue.put(("pitch", self.freq_to_note(f0)))
                else:
                    self.gui_queue.put(("pitch", None))
            except Exception as e:
                # print(f"Worker error: {e}")
                time.sleep(0.1)

    def freq_to_note(self, freq):
        try:
            # Standard conversion: A4 (440Hz) is MIDI 69
            # n = 12 * log2(f/440) + 69
            n = 12 * math.log2(freq / 440.0) + 69
            note_number = round(n)
            
            # Target frequency of the perfect note
            target_freq = 440.0 * (2.0 ** ((note_number - 69) / 12.0))
            cents = 1200 * math.log2(freq / target_freq)
            
            note_name = NOTE_NAMES[note_number % 12]
            # Standard MIDI Octave: 60 // 12 - 1 = 4 (C4)
            # For 55 (G3): 55 // 12 - 1 = 4 - 1 = 3
            octave = (note_number // 12) - 1
            
            return f"{note_name}{octave}", cents, freq
        except:
            return None

    def update_gui(self):
        width = self.canvas.winfo_width()
        if width > 1:
            center = width / 2
            if not self.center_line:
                self.center_line = self.canvas.create_line(center, 0, center, 50, fill="white", width=2)
            else:
                self.canvas.coords(self.center_line, center, 0, center, 50)

        try:
            while True:
                msg_type, data = self.gui_queue.get_nowait()
                if msg_type == "raw_vol":
                    v_w = self.vol_canvas.winfo_width()
                    if v_w > 1:
                        self.vol_canvas.coords(self.vol_bar, 0, 0, min(v_w, data * v_w * 10), 10)
                elif msg_type == "conf":
                    c_w = self.conf_canvas.winfo_width()
                    if c_w > 1:
                        self.conf_canvas.coords(self.conf_bar, 0, 0, data * c_w, 10)
                elif msg_type == "pitch":
                    if data is None:
                        self.note_label.config(text="--", fg="#ecf0f1")
                        self.canvas.coords(self.cents_indicator, 0, 0, 0, 0)
                    else:
                        note, cents, freq = data
                        self.note_label.config(text=note)
                        self.freq_label.config(text=f"{freq:.2f} Hz")
                        center = self.canvas.winfo_width() / 2
                        offset = (max(-50, min(50, cents)) / 50.0) * (center * 0.8)
                        self.canvas.coords(self.cents_indicator, center + offset - 6, 5, center + offset + 6, 45)
                        color = "#2ecc71" if abs(cents) < 5 else ("#f1c40f" if abs(cents) < 15 else "#e74c3c")
                        self.note_label.config(fg=color)
                        self.canvas.itemconfig(self.cents_indicator, fill=color)
        except queue.Empty:
            pass
        
        if self.is_running:
            self.root.after(30, self.update_gui)

    def on_closing(self):
        self.is_running = False
        if hasattr(self, 'stream'):
            self.stream.stop()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = IntonationApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()
