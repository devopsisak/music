import threading
import numpy as np
import soundfile as sf
import sounddevice as sd
from scipy import signal
from scipy.ndimage import median_filter
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

BANDS = [31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
NPERSEG, NOVERLAP = 2048, 1536


# ---------------- DSP ----------------
def peaking(f0, gain_db, sr, q=1.4):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2 * q)
    b = np.array([1 + alpha * A, -2 * np.cos(w0), 1 - alpha * A])
    a = np.array([1 + alpha / A, -2 * np.cos(w0), 1 - alpha / A])
    return b / a[0], a / a[0]


def equalizer(x, sr, gains):
    for f0, g in zip(BANDS, gains):
        if abs(g) < 0.05 or f0 >= sr * 0.45:
            continue
        b, a = peaking(f0, g, sr)
        x = signal.lfilter(b, a, x, axis=0)
    return x


def hpss_mask(x, sr, k=17):
    """Harmonic mask by median filtering (melody vs drums). Pure math."""
    mono = x.mean(axis=1)
    _, _, Z = signal.stft(mono, sr, nperseg=NPERSEG, noverlap=NOVERLAP)
    S = np.abs(Z)
    H = median_filter(S, size=(1, k))   # smooth along time -> harmonic
    P = median_filter(S, size=(k, 1))   # smooth along freq -> percussive
    return H ** 2 / (H ** 2 + P ** 2 + 1e-10)


def apply_mask(x, sr, M):
    out = np.zeros_like(x)
    for c in range(x.shape[1]):
        _, _, Z = signal.stft(x[:, c], sr, nperseg=NPERSEG, noverlap=NOVERLAP)
        _, y = signal.istft(Z * M, sr, nperseg=NPERSEG, noverlap=NOVERLAP)
        n = min(len(y), len(x))
        out[:n, c] = y[:n]
    return out


def vocal_process(x, sr, mode, amount, keep_bass):
    if x.shape[1] < 2 or mode == "Off":
        return x
    L, R = x[:, 0], x[:, 1]
    mid = (L + R) / 2
    if mode == "Remove vocals":
        outL, outR = L - amount * mid, R - amount * mid
        if keep_bass:  # bass and kick are also centered, put them back
            sos = signal.butter(4, 150, "lp", fs=sr, output="sos")
            bass = signal.sosfilt(sos, mid) * amount
            outL, outR = outL + bass, outR + bass
        return np.stack([outL, outR], axis=1)
    if mode == "Vocals only (rough)":
        sos = signal.butter(4, [200, 6000], "bp", fs=sr, output="sos")
        v = signal.sosfilt(sos, mid)
        return np.stack([v, v], axis=1)
    return x


def compressor(x, sr, thr_db, ratio, makeup_db):
    if ratio <= 1.01 and makeup_db == 0:
        return x
    level = np.max(np.abs(x), axis=1)
    b, a = signal.butter(1, 20, "lp", fs=sr)
    env = np.maximum(signal.lfilter(b, a, level), 1e-6)
    over = np.maximum(20 * np.log10(env) - thr_db, 0)
    gain_db = -over * (1 - 1 / ratio) + makeup_db
    return x * (10 ** (gain_db / 20))[:, None]


def reverb(x, sr, decay, mix):
    if mix < 0.01:
        return x
    n = int(sr * decay)
    t = np.arange(n) / sr
    rng = np.random.default_rng(1)
    ir = rng.standard_normal((n, 2)) * np.exp(-6.9 * t / decay)[:, None]
    b, a = signal.butter(1, 6000, "lp", fs=sr)
    ir = signal.lfilter(b, a, ir, axis=0)
    ir /= np.sqrt(np.sum(ir ** 2, axis=0))
    wet = np.stack(
        [signal.fftconvolve(x[:, c], ir[:, c % 2])[: len(x)] for c in range(x.shape[1])],
        axis=1,
    )
    return (1 - mix) * x + mix * wet


# ---------------- GUI ----------------
class App:
    def __init__(self, root):
        self.root = root
        root.title("Pure DSP Audio Studio (no AI)")
        self.x = None
        self.sr = 44100
        self.drums = None
        self.melody = None
        self.busy = False
        self.status = tk.StringVar(value="Open an audio file (wav, flac, ogg, mp3)")

        top = ttk.Frame(root, padding=6)
        top.pack(fill="x")
        ttk.Button(top, text="Open", command=self.open_file).pack(side="left", padx=2)
        ttk.Button(top, text="Play", command=lambda: self.run("play")).pack(side="left", padx=2)
        ttk.Button(top, text="Stop", command=sd.stop).pack(side="left", padx=2)
        ttk.Button(top, text="Save", command=lambda: self.run("save")).pack(side="left", padx=2)

        # Instrument group mixer
        mix = ttk.LabelFrame(root, text="Instrument groups (drums vs melody split)", padding=6)
        mix.pack(fill="x", padx=6, pady=3)
        self.v_drums = tk.DoubleVar(value=100)
        self.v_melody = tk.DoubleVar(value=100)
        self.slider(mix, "Drums %", self.v_drums, 0, 200)
        self.slider(mix, "Melody %", self.v_melody, 0, 200)

        # Vocal
        voc = ttk.LabelFrame(root, text="Vocal", padding=6)
        voc.pack(fill="x", padx=6, pady=3)
        self.v_vmode = tk.StringVar(value="Off")
        ttk.Combobox(voc, textvariable=self.v_vmode, state="readonly", width=20,
                     values=["Off", "Remove vocals", "Vocals only (rough)"]).pack(side="left")
        self.v_vamt = tk.DoubleVar(value=100)
        self.slider(voc, "Amount %", self.v_vamt, 0, 100)
        self.v_keepbass = tk.BooleanVar(value=True)
        ttk.Checkbutton(voc, text="Keep bass", variable=self.v_keepbass).pack(side="left", padx=6)

        # EQ
        eq = ttk.LabelFrame(root, text="10-band equalizer (dB)", padding=6)
        eq.pack(fill="x", padx=6, pady=3)
        self.eq_vars = []
        for f in BANDS:
            col = ttk.Frame(eq)
            col.pack(side="left", padx=4)
            v = tk.DoubleVar(value=0)
            self.eq_vars.append(v)
            tk.Scale(col, from_=12, to=-12, resolution=0.5, orient="vertical",
                     variable=v, length=130).pack()
            ttk.Label(col, text=f"{f}" if f < 1000 else f"{f // 1000}k").pack()
        ttk.Button(eq, text="Reset EQ", command=lambda: [v.set(0) for v in self.eq_vars]).pack(side="left", padx=10)

        # Compressor + reverb
        fx = ttk.LabelFrame(root, text="Compressor and Reverb", padding=6)
        fx.pack(fill="x", padx=6, pady=3)
        self.v_thr = tk.DoubleVar(value=0)
        self.v_ratio = tk.DoubleVar(value=1)
        self.v_makeup = tk.DoubleVar(value=0)
        self.v_rmix = tk.DoubleVar(value=0)
        self.v_rdec = tk.DoubleVar(value=1.5)
        self.slider(fx, "Threshold dB", self.v_thr, -50, 0)
        self.slider(fx, "Ratio", self.v_ratio, 1, 12)
        self.slider(fx, "Makeup dB", self.v_makeup, 0, 18)
        self.slider(fx, "Reverb mix", self.v_rmix, 0, 1, 0.01)
        self.slider(fx, "Reverb sec", self.v_rdec, 0.3, 5, 0.1)

        ttk.Label(root, textvariable=self.status, padding=6).pack(fill="x")

    def slider(self, parent, text, var, lo, hi, res=1):
        f = ttk.Frame(parent)
        f.pack(side="left", padx=6)
        ttk.Label(f, text=text).pack()
        tk.Scale(f, from_=lo, to=hi, resolution=res, orient="horizontal",
                 variable=var, length=110).pack()

    def set_status(self, msg):
        self.root.after(0, lambda: self.status.set(msg))

    def open_file(self):
        path = filedialog.askopenfilename(
            filetypes=[("Audio", "*.wav *.flac *.ogg *.mp3"), ("All", "*.*")])
        if not path:
            return
        try:
            data, sr = sf.read(path, always_2d=True, dtype="float64")
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        self.x, self.sr = data[:, :2], sr
        self.drums = self.melody = None
        self.status.set(f"Loaded: {len(data) / sr:.1f} sec, {sr} Hz")

    def params(self):
        return dict(
            drums=self.v_drums.get() / 100, melody=self.v_melody.get() / 100,
            vmode=self.v_vmode.get(), vamt=self.v_vamt.get() / 100,
            keepbass=self.v_keepbass.get(),
            eq=[v.get() for v in self.eq_vars],
            thr=self.v_thr.get(), ratio=self.v_ratio.get(), makeup=self.v_makeup.get(),
            rmix=self.v_rmix.get(), rdec=self.v_rdec.get(),
        )

    def render(self, p):
        x, sr = self.x, self.sr
        if abs(p["drums"] - 1) > 0.01 or abs(p["melody"] - 1) > 0.01:
            if self.drums is None:
                self.set_status("Splitting drums/melody (takes some time)...")
                M = hpss_mask(x, sr)
                self.melody = apply_mask(x, sr, M)
                self.drums = apply_mask(x, sr, 1 - M)
            x = self.drums * p["drums"] + self.melody * p["melody"]
        self.set_status("Processing...")
        x = vocal_process(x, sr, p["vmode"], p["vamt"], p["keepbass"])
        x = equalizer(x, sr, p["eq"])
        x = compressor(x, sr, p["thr"], p["ratio"], p["makeup"])
        x = reverb(x, sr, p["rdec"], p["rmix"])
        peak = np.max(np.abs(x))
        if peak > 0.99:
            x = x * (0.95 / peak)
        return x

    def run(self, action):
        if self.x is None:
            messagebox.showinfo("Info", "Open a file first")
            return
        if self.busy:
            return
        p = self.params()
        out_path = None
        if action == "save":
            out_path = filedialog.asksaveasfilename(
                defaultextension=".wav", filetypes=[("WAV", "*.wav"), ("FLAC", "*.flac")])
            if not out_path:
                return
        self.busy = True

        def work():
            try:
                y = self.render(p)
                if action == "play":
                    sd.stop()
                    sd.play(y.astype(np.float32), self.sr)
                    self.set_status("Playing...")
                else:
                    sf.write(out_path, y, self.sr, subtype="PCM_24")
                    self.set_status(f"Saved: {out_path}")
            except Exception as e:
                self.set_status(f"Error: {e}")
            finally:
                self.busy = False

        threading.Thread(target=work, daemon=True).start()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
