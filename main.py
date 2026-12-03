"""Pure DSP Audio Studio v2 (no AI)
- Live: move any slider while the song plays, you hear it at once
- Time range: Start / End (type time or click "= now"), Loop, Save only the range
- Instruments: Drums, Bass, Vocals, Guitar, Piano (split by math, so approximate)
- Each instrument has its own volume AND its own 10-band equalizer
"""
import threading
import numpy as np
import soundfile as sf
import sounddevice as sd
from scipy import signal
from scipy.ndimage import median_filter
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

BANDS = [31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
STEMS = ["Drums", "Bass", "Vocals", "Guitar", "Piano"]
TARGETS = ["Master"] + STEMS
NPERSEG, NOVERLAP = 2048, 1536
BLOCK = 4096


# ---------------- helpers ----------------
def fmt(t):
    m, s = divmod(round(t * 100), 6000)
    return f"{m}:{s / 100:05.2f}"


def parse_time(s):
    t = 0.0
    for p in s.strip().split(":"):
        t = t * 60 + float(p)
    return t


# ---------------- DSP ----------------
def peaking(f0, gain_db, sr, q=1.4):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2 * q)
    b = np.array([1 + alpha * A, -2 * np.cos(w0), 1 - alpha * A])
    a = np.array([1 + alpha / A, -2 * np.cos(w0), 1 - alpha / A])
    return b / a[0], a / a[0]


def eq_coefs(gains, sr):
    out = []
    for i, (f0, g) in enumerate(zip(BANDS, gains)):
        if abs(g) < 0.05 or f0 >= sr * 0.45:
            continue
        b, a = peaking(f0, g, sr)
        out.append((i, b, a))
    return out


def split_chunk(x, sr, bass_hz, split_hz, k=17):
    """Split stereo audio into 5 stems. The 5 masks add up to 1,
    so all stems together = original song."""
    f, _, ZL = signal.stft(x[:, 0], sr, nperseg=NPERSEG, noverlap=NOVERLAP)
    _, _, ZR = signal.stft(x[:, 1], sr, nperseg=NPERSEG, noverlap=NOVERLAP)
    aL, aR = np.abs(ZL), np.abs(ZR)
    S = ((aL + aR) / 2).astype(np.float32)
    H = median_filter(S, size=(1, k))      # smooth in time -> harmonic (melody)
    P = median_filter(S, size=(k, 1))      # smooth in freq -> percussive (drums)
    Mh = H ** 2 / (H ** 2 + P ** 2 + 1e-10)
    Mp = 1 - Mh
    fr = f[:, None] + 1e-9
    wb = 1 / (1 + (fr / bass_hz) ** 4)                                  # low = bass
    wv = 1 / (1 + (200 / fr) ** 4) / (1 + (fr / 5000) ** 4)             # voice band
    c = 2 * np.minimum(aL, aR) / (aL + aR + 1e-10)                      # 1 = centre
    cv = c ** 2 * wv
    g = 1 / (1 + (split_hz / fr) ** 2)                                  # high = guitar
    rest = Mh * (1 - wb) * (1 - cv)
    masks = [Mp, Mh * wb, Mh * (1 - wb) * cv, rest * g, rest * (1 - g)]
    out = np.zeros((5, len(x), 2), np.float32)
    for i, m in enumerate(masks):
        for ch, Z in enumerate((ZL, ZR)):
            _, y = signal.istft(Z * m, sr, nperseg=NPERSEG, noverlap=NOVERLAP)
            n = min(len(y), len(x))
            out[i, :n, ch] = y[:n]
    return out


def separate(x, sr, bass_hz, split_hz, progress):
    """Work in 20 sec pieces (less RAM). 1 sec extra on each side hides the edges."""
    n = len(x)
    chunk, pad = sr * 20, sr
    out = np.zeros((5, n, 2), np.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        a, b = max(0, s - pad), min(n, e + pad)
        st = split_chunk(x[a:b], sr, bass_hz, split_hz)
        out[:, s:e] = st[:, s - a:e - a]
        progress(e / n)
    return out


def make_ir(sr, decay):
    n = int(sr * decay)
    t = np.arange(n) / sr
    rng = np.random.default_rng(1)
    ir = rng.standard_normal((n, 2)) * np.exp(-6.9 * t / decay)[:, None]
    b, a = signal.butter(1, 6000, "lp", fs=sr)
    ir = signal.lfilter(b, a, ir, axis=0)
    return ir / np.sqrt(np.sum(ir ** 2, axis=0))


def soft_limit(y):
    a = np.abs(y)
    over = a > 0.9
    if over.any():
        y = np.where(over, np.sign(y) * (0.9 + 0.1 * np.tanh((a - 0.9) / 0.1)), y)
    return y


class Chain:
    """Effect chain. It remembers filter state, so sound stays smooth block after block."""

    def __init__(self, sr):
        self.sr = sr
        self.env_ba = signal.butter(1, 20, "lp", fs=sr)
        self.reset()

    def reset(self):
        self.zi = {}
        self.env_zi = None
        self.tail = None
        self.ir = None
        self.ir_key = None

    def eq(self, key, x, coefs):
        for i, b, a in coefs:
            zi = self.zi.get((key, i))
            if zi is None:
                zi = np.zeros((2, x.shape[1]))
            x, self.zi[(key, i)] = signal.lfilter(b, a, x, axis=0, zi=zi)
        return x

    def comp(self, x, thr_db, ratio, makeup_db):
        if ratio <= 1.01 and makeup_db == 0:
            return x
        level = np.max(np.abs(x), axis=1)
        b, a = self.env_ba
        if self.env_zi is None:
            self.env_zi = signal.lfilter_zi(b, a) * level[0]
        env, self.env_zi = signal.lfilter(b, a, level, zi=self.env_zi)
        env = np.maximum(env, 1e-6)
        over = np.maximum(20 * np.log10(env) - thr_db, 0)
        gain_db = -over * (1 - 1 / ratio) + makeup_db
        return x * (10 ** (gain_db / 20))[:, None]

    def reverb(self, x, decay, mix):
        if mix < 0.01:
            self.tail = None
            return x
        key = round(decay, 1)
        if key != self.ir_key:
            self.ir, self.ir_key, self.tail = make_ir(self.sr, key), key, None
        n = len(x)
        wet = np.stack([signal.fftconvolve(x[:, c], self.ir[:, c]) for c in range(2)], axis=1)
        if self.tail is not None and len(self.tail) == len(self.ir) - 1:
            wet[:len(self.tail)] += self.tail
        self.tail = wet[n:].copy()
        return (1 - mix) * x + mix * wet[:n]

    def process(self, st, P):
        """st = stems block (5, n, 2). P = current settings."""
        y = np.zeros((st.shape[1], 2))
        for i, name in enumerate(STEMS):
            g = P["gain"][i]
            if g < 0.001:
                continue
            y += self.eq(name, st[i] * g, P["eq"][name])
        y = self.eq("Master", y, P["eq"]["Master"])
        y = self.comp(y, P["thr"], P["ratio"], P["makeup"])
        y = self.reverb(y, P["rdec"], P["rmix"])
        return y * P["vol"]


# ---------------- GUI ----------------
class App:
    def __init__(self, root):
        self.root = root
        root.title("Pure DSP Audio Studio v2 (no AI)")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.x = None
        self.stems = None
        self.sr, self.n = 44100, 0
        self.pos = self.start = self.end = 0
        self.playing = self.loop = self.dragging = False
        self.stream = None
        self.err = None
        self.P = None
        self._eqc = {}
        self.chain = Chain(self.sr)
        self.status = tk.StringVar(value="Click Open and choose a song")

        # top buttons
        top = ttk.Frame(root, padding=6)
        top.pack(fill="x")
        self.v_play = tk.StringVar(value="Play")
        ttk.Button(top, text="Open", command=self.open_file).pack(side="left", padx=2)
        ttk.Button(top, textvariable=self.v_play, command=self.toggle).pack(side="left", padx=2)
        ttk.Button(top, text="Stop", command=self.stop).pack(side="left", padx=2)
        ttk.Button(top, text="Save range", command=self.save).pack(side="left", padx=2)
        self.v_loop = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Loop range", variable=self.v_loop).pack(side="left", padx=8)
        self.v_loop.trace_add("write", self.sync)

        # seek bar
        sk = ttk.Frame(root, padding=(6, 0))
        sk.pack(fill="x")
        self.v_seek = tk.DoubleVar(value=0)
        self.seek = tk.Scale(sk, from_=0, to=1, resolution=0.01, orient="horizontal",
                             variable=self.v_seek, showvalue=False)
        self.seek.pack(side="left", fill="x", expand=True)
        self.seek.bind("<ButtonPress-1>", lambda e: setattr(self, "dragging", True))
        self.seek.bind("<ButtonRelease-1>", self.on_seek)
        self.tlabel = tk.StringVar(value="0:00.00 / 0:00.00")
        ttk.Label(sk, textvariable=self.tlabel, width=20).pack(side="left", padx=6)

        # time range
        rg = ttk.LabelFrame(root, text="Time range (type mm:ss.ss + Enter, or click '= now' while playing)",
                            padding=6)
        rg.pack(fill="x", padx=6, pady=3)
        self.v_start = tk.StringVar(value="0:00.00")
        self.v_end = tk.StringVar(value="0:00.00")
        for label, var, which in (("Start", self.v_start, "start"), ("End", self.v_end, "end")):
            ttk.Label(rg, text=label).pack(side="left")
            e = ttk.Entry(rg, textvariable=var, width=9)
            e.pack(side="left", padx=3)
            e.bind("<Return>", lambda ev: self.apply_range())
            e.bind("<FocusOut>", lambda ev: self.apply_range())
            ttk.Button(rg, text="= now", width=7,
                       command=lambda w=which: self.set_now(w)).pack(side="left", padx=(0, 12))
        ttk.Button(rg, text="Full song", command=self.full).pack(side="left")

        # instruments
        ins = ttk.LabelFrame(root, text="Instruments - volume % (split by math, not AI: approximate)",
                             padding=6)
        ins.pack(fill="x", padx=6, pady=3)
        self.v_gain = []
        for s in STEMS:
            v = tk.DoubleVar(value=100)
            self.v_gain.append(v)
            self.slider(ins, s, v, 0, 200)
        ff = ttk.Frame(ins)
        ff.pack(side="left", padx=10)
        ttk.Label(ff, text="Quick focus").pack()
        self.v_focus = tk.StringVar(value="All normal")
        opts = (["All normal"] + [f"{s} main focus" for s in STEMS]
                + [f"{s} in background" for s in STEMS])
        cb = ttk.Combobox(ff, textvariable=self.v_focus, state="readonly", width=20, values=opts)
        cb.pack()
        cb.bind("<<ComboboxSelected>>", self.focus)
        self.v_bass = tk.DoubleVar(value=200)
        self.v_split = tk.DoubleVar(value=900)
        self.slider(ins, "Bass cut Hz", self.v_bass, 80, 400, watch=False)
        self.slider(ins, "Piano|Guitar Hz", self.v_split, 300, 3000, watch=False)
        ttk.Button(ins, text="Re-split", command=self.split_job).pack(side="left", padx=6)

        # equalizer (one set of sliders, choose target)
        eq = ttk.LabelFrame(root, text="10-band equalizer (dB) - choose Master or one instrument", padding=6)
        eq.pack(fill="x", padx=6, pady=3)
        self.eq_vars = {t: [tk.DoubleVar(value=0) for _ in BANDS] for t in TARGETS}
        left = ttk.Frame(eq)
        left.pack(side="left", padx=4)
        self.v_target = tk.StringVar(value="Master")
        cb2 = ttk.Combobox(left, textvariable=self.v_target, state="readonly", width=10, values=TARGETS)
        cb2.pack()
        cb2.bind("<<ComboboxSelected>>", self.pick_target)
        ttk.Button(left, text="Reset EQ", command=self.reset_eq).pack(pady=6)
        self.scales = []
        for i, f in enumerate(BANDS):
            col = ttk.Frame(eq)
            col.pack(side="left", padx=4)
            sc = tk.Scale(col, from_=12, to=-12, resolution=0.5, orient="vertical",
                          variable=self.eq_vars["Master"][i], length=130)
            sc.pack()
            self.scales.append(sc)
            ttk.Label(col, text=f"{f}" if f < 1000 else f"{f // 1000}k").pack()
        for vs in self.eq_vars.values():
            for v in vs:
                v.trace_add("write", self.sync)

        # compressor + reverb + master volume
        fx = ttk.LabelFrame(root, text="Compressor, Reverb, Volume", padding=6)
        fx.pack(fill="x", padx=6, pady=3)
        self.v_thr = tk.DoubleVar(value=0)
        self.v_ratio = tk.DoubleVar(value=1)
        self.v_makeup = tk.DoubleVar(value=0)
        self.v_rmix = tk.DoubleVar(value=0)
        self.v_rdec = tk.DoubleVar(value=1.5)
        self.v_vol = tk.DoubleVar(value=100)
        self.slider(fx, "Threshold dB", self.v_thr, -50, 0)
        self.slider(fx, "Ratio", self.v_ratio, 1, 12)
        self.slider(fx, "Makeup dB", self.v_makeup, 0, 18)
        self.slider(fx, "Reverb mix", self.v_rmix, 0, 1, 0.01)
        self.slider(fx, "Reverb sec", self.v_rdec, 0.3, 3, 0.1)
        self.slider(fx, "Volume %", self.v_vol, 0, 150)

        ttk.Label(root, textvariable=self.status, padding=6).pack(fill="x")
        self.sync()
        self.tick()

    # ----- small helpers -----
    def slider(self, parent, text, var, lo, hi, res=1, watch=True):
        f = ttk.Frame(parent)
        f.pack(side="left", padx=6)
        ttk.Label(f, text=text).pack()
        tk.Scale(f, from_=lo, to=hi, resolution=res, orient="horizontal",
                 variable=var, length=110).pack()
        if watch:
            var.trace_add("write", self.sync)

    def set_status(self, msg):
        self.root.after(0, lambda: self.status.set(msg))

    def sync(self, *_):
        """Copy slider values into plain Python data. The audio thread reads it every block = LIVE."""
        try:
            for t in TARGETS:
                g = tuple(v.get() for v in self.eq_vars[t])
                if t not in self._eqc or self._eqc[t][0] != g:
                    self._eqc[t] = (g, eq_coefs(g, self.sr))
            self.loop = self.v_loop.get()
            self.P = dict(
                gain=[v.get() / 100 for v in self.v_gain],
                vol=self.v_vol.get() / 100,
                eq={t: self._eqc[t][1] for t in TARGETS},
                thr=self.v_thr.get(), ratio=self.v_ratio.get(), makeup=self.v_makeup.get(),
                rmix=self.v_rmix.get(), rdec=self.v_rdec.get(),
            )
        except (tk.TclError, AttributeError):
            pass

    def focus(self, *_):
        c = self.v_focus.get()
        for i, s in enumerate(STEMS):
            if c == "All normal":
                g = 100
            elif c == f"{s} main focus":
                g = 160
            elif c == f"{s} in background":
                g = 35
            else:
                g = 55 if c.endswith("main focus") else 100
            self.v_gain[i].set(g)

    def pick_target(self, *_):
        for sc, v in zip(self.scales, self.eq_vars[self.v_target.get()]):
            sc.config(variable=v)

    def reset_eq(self):
        for v in self.eq_vars[self.v_target.get()]:
            v.set(0)

    # ----- time range -----
    def apply_range(self):
        if self.x is None:
            return
        try:
            s = int(max(0, parse_time(self.v_start.get())) * self.sr)
            e = int(parse_time(self.v_end.get()) * self.sr)
        except ValueError:
            s, e = self.start, self.end
        s, e = min(max(s, 0), self.n), min(max(e, 0), self.n)
        if e > self.n - self.sr // 50:
            e = self.n
        if e - s < BLOCK:
            e = min(self.n, s + BLOCK)
            s = max(0, e - BLOCK)
        self.start, self.end = s, e
        self.v_start.set(fmt(s / self.sr))
        self.v_end.set(fmt(e / self.sr))
        self.pos = min(max(self.pos, s), e - 1)

    def set_now(self, which):
        if self.x is None:
            return
        (self.v_start if which == "start" else self.v_end).set(fmt(self.pos / self.sr))
        self.apply_range()

    def full(self):
        if self.x is None:
            return
        self.v_start.set(fmt(0))
        self.v_end.set(fmt(self.n / self.sr))
        self.apply_range()

    def on_seek(self, e=None):
        self.dragging = False
        if self.x is not None:
            self.pos = min(max(int(self.v_seek.get() * self.sr), self.start), self.end - 1)

    # ----- file + split -----
    def open_file(self):
        path = filedialog.askopenfilename(
            filetypes=[("Audio", "*.wav *.flac *.ogg *.mp3"), ("All", "*.*")])
        if not path:
            return
        try:
            data, sr = sf.read(path, always_2d=True, dtype="float32")
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        self.playing = False
        self.x, self.sr = np.ascontiguousarray(data[:, :2]), sr
        self.n = len(self.x)
        self.pos, self.start, self.end = 0, 0, self.n
        self.chain = Chain(sr)
        self._eqc = {}
        self.v_start.set(fmt(0))
        self.v_end.set(fmt(self.n / sr))
        self.seek.config(to=self.n / sr)
        try:
            if self.stream:
                self.stream.stop()
                self.stream.close()
            self.stream = sd.OutputStream(samplerate=sr, channels=2, dtype="float32",
                                          blocksize=BLOCK, callback=self.cb)
            self.stream.start()
        except Exception as e:
            messagebox.showerror("Audio device error", str(e))
            return
        self.sync()
        self.split_job()

    def split_job(self):
        if self.x is None:
            return
        self.playing = False
        self.stems = None
        x, sr = self.x, self.sr
        bass, split = self.v_bass.get(), self.v_split.get()

        def work():
            try:
                st = separate(x, sr, bass, split,
                              lambda f: self.set_status(f"Splitting instruments... {int(f * 100)}%"))

                def done():
                    self.stems = st
                    self.status.set("Ready. Press Play. Move any slider while playing.")
                self.root.after(0, done)
            except Exception as e:
                self.set_status(f"Error: {e}")

        threading.Thread(target=work, daemon=True).start()

    # ----- play -----
    def toggle(self):
        if self.x is None:
            messagebox.showinfo("Info", "Open a file first")
            return
        if self.stems is None:
            messagebox.showinfo("Info", "Wait, instruments are still splitting")
            return
        if self.playing:
            self.playing = False
            return
        self.apply_range()
        if not (self.start <= self.pos < self.end):
            self.pos = self.start
        self.playing = True

    def stop(self):
        self.playing = False
        self.pos = self.start
        self.chain.reset()

    def cb(self, outdata, frames, t, status):
        """Audio thread: makes each block with the newest slider values."""
        try:
            if not self.playing or self.stems is None:
                outdata.fill(0)
                return
            if self.pos < self.start:
                self.pos = self.start
            parts, need = [], frames
            while need > 0:
                if self.pos >= self.end:
                    if self.loop:
                        self.pos = self.start
                    else:
                        break
                m = min(need, self.end - self.pos)
                parts.append(self.stems[:, self.pos:self.pos + m])
                self.pos += m
                need -= m
            if not parts:
                outdata.fill(0)
                self.playing = False
                self.pos = self.start
                return
            st = np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
            y = soft_limit(self.chain.process(st, self.P))
            outdata[:len(y)] = y
            outdata[len(y):] = 0
            if need > 0:
                self.playing = False
                self.pos = self.start
        except Exception as e:
            outdata.fill(0)
            self.err = str(e)

    def tick(self):
        if self.x is not None:
            t = self.pos / self.sr
            if not self.dragging:
                self.v_seek.set(t)
            self.tlabel.set(f"{fmt(t)} / {fmt(self.n / self.sr)}")
        self.v_play.set("Pause" if self.playing else "Play")
        if self.err:
            self.status.set("Error: " + self.err)
            self.err = None
        self.root.after(100, self.tick)

    # ----- save -----
    def save(self):
        if self.x is None or self.stems is None:
            messagebox.showinfo("Info", "Open a file and wait for the split first")
            return
        self.apply_range()
        path = filedialog.asksaveasfilename(
            defaultextension=".wav", filetypes=[("WAV", "*.wav"), ("FLAC", "*.flac")])
        if not path:
            return
        P, s, e, sr, stems = self.P, self.start, self.end, self.sr, self.stems

        def work():
            try:
                ch, out, step = Chain(sr), [], 16384
                for a in range(s, e, step):
                    b = min(a + step, e)
                    out.append(ch.process(stems[:, a:b], P))
                    self.set_status(f"Saving... {int((b - s) / (e - s) * 100)}%")
                if P["rmix"] > 0.01:  # let the reverb tail finish
                    silence = np.zeros((5, int(sr * P["rdec"]), 2), np.float32)
                    out.append(ch.process(silence, P))
                y = np.concatenate(out)
                peak = np.max(np.abs(y))
                if peak > 0.99:
                    y = y * (0.95 / peak)
                sf.write(path, y, sr, subtype="PCM_24")
                self.set_status(f"Saved: {path}")
            except Exception as ex:
                self.set_status(f"Error: {ex}")

        threading.Thread(target=work, daemon=True).start()

    def close(self):
        self.playing = False
        try:
            if self.stream:
                self.stream.stop()
                self.stream.close()
        except Exception:
            pass
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
