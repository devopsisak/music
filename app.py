import sys, os, math, ctypes, threading
import numpy as np, soundfile as sf, sounddevice as sd
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# ---------- connect Python <-> C ----------
FP = ctypes.POINTER(ctypes.c_float)
def _load():
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    lib = ctypes.CDLL(os.path.join(base, "dsp.dll" if os.name == "nt" else "libdsp.so"))
    lib.eq_run.argtypes = [FP, ctypes.c_int, FP, FP, ctypes.c_int]
    lib.comp_run.argtypes = [FP, ctypes.c_int, FP] + [ctypes.c_float] * 4
    lib.rev_new.argtypes = [ctypes.c_int]; lib.rev_new.restype = ctypes.c_void_p
    lib.rev_free.argtypes = [ctypes.c_void_p]
    lib.rev_run.argtypes = [ctypes.c_void_p, FP, FP, ctypes.c_int, ctypes.c_float, ctypes.c_float]
    return lib
LIB = _load()
P = lambda a: a.ctypes.data_as(FP)

FREQS = [60, 250, 1000, 4000, 12000]   # the 5 equalizer bands of every instrument

def peq(sr, f, db, q=1.0):
    A = 10 ** (db / 40); w = 2 * math.pi * min(f, 0.45 * sr) / sr
    al = math.sin(w) / (2 * q); c = math.cos(w)
    a0 = 1 + al / A
    return [(1 + al * A) / a0, -2 * c / a0, (1 - al * A) / a0, -2 * c / a0, (1 - al / A) / a0]

def lpf(sr, fc, q=0.7071):
    w = 2 * math.pi * min(fc, 0.45 * sr) / sr; al = math.sin(w) / (2 * q); c = math.cos(w); a0 = 1 + al
    return [(1 - c) / 2 / a0, (1 - c) / a0, (1 - c) / 2 / a0, -2 * c / a0, (1 - al) / a0]

# ---------- one instrument = one track with its own settings ----------
class Track:
    def __init__(self, name, data):
        self.name, self.data = name, data
        self.gain = 0.0; self.pan = 0.0; self.mute = False; self.solo = False
        self.eq = [0.0] * 5; self.comp = 0.0; self.echo = 0.0
        self.coef = np.zeros((5, 5), np.float32); self.state = np.zeros((5, 4), np.float32)
        self.env = np.zeros(1, np.float32); self.dirty = True
    def refresh(self, sr):
        self.dirty = False
        for k in range(5):
            self.coef[k] = peq(sr, FREQS[k], self.eq[k])
    def reset(self):
        self.state[:] = 0; self.env[:] = 0; self.dirty = True

# ---------- the mixing engine (works without any window) ----------
class Engine:
    MINLOOP = 8192
    def __init__(self, tracks, sr):
        self.tracks, self.sr = tracks, sr
        self.length = max(len(t.data) for t in tracks)
        self.pos = 0; self.playing = False
        self.loop = False; self.A = 0; self.B = self.length
        self.master = 1.0; self.echo_level = 0.5; self.room = 0.6
        self.att = math.exp(-1 / (0.005 * sr)); self.rel = math.exp(-1 / (0.15 * sr))
        self.lock = threading.Lock(); self.rev = LIB.rev_new(sr)
    def close(self):
        LIB.rev_free(self.rev); self.rev = None
    def reset(self):
        for t in self.tracks: t.reset()
        LIB.rev_free(self.rev); self.rev = LIB.rev_new(self.sr)
    def seek(self, sec):
        self.pos = int(max(0, min(sec * self.sr, self.length - 1)))
    def _slice(self, d, pos, n):
        if self.loop and self.B - self.A >= self.MINLOOP and pos < self.B < pos + n:
            s = np.concatenate((d[pos:self.B], d[self.A:self.A + n - (self.B - pos)]))
        else:
            s = d[pos:pos + n]
        if len(s) < n:
            s = np.pad(s, ((0, n - len(s)), (0, 0)))
        return s.copy()
    def _mix(self, n):
        pos = self.pos
        out = np.zeros((n, 2), np.float32); send = np.zeros((n, 2), np.float32)
        solo = any(t.solo for t in self.tracks)
        for t in self.tracks:
            if t.mute or (solo and not t.solo): continue
            x = self._slice(t.data, pos, n)
            if t.dirty: t.refresh(self.sr)
            if any(t.eq): LIB.eq_run(P(x), n, P(t.coef), P(t.state), 5)
            if t.comp > 0: LIB.comp_run(P(x), n, P(t.env), 0.1, 1 + 5 * t.comp, self.att, self.rel)
            ang = (t.pan + 1) * math.pi / 4
            g = 10 ** ((t.gain + 6 * t.comp) / 20) * 1.4142
            x *= np.array([math.cos(ang) * g, math.sin(ang) * g], np.float32)
            out += x
            if t.echo > 0: send += x * t.echo
        if self.echo_level > 0:
            wet = np.zeros((n, 2), np.float32)
            LIB.rev_run(self.rev, P(send), P(wet), n, self.room, 0.4)
            out += wet * self.echo_level
        out *= self.master
        a = np.abs(out); m = a > 0.8                     # soft limiter, no harsh clipping
        if m.any(): out[m] = np.sign(out[m]) * (0.8 + 0.2 * np.tanh((a[m] - 0.8) / 0.2))
        nxt = pos + n
        if self.loop and self.B - self.A >= self.MINLOOP and pos < self.B <= nxt:
            nxt = self.A + (nxt - self.B)
        self.pos = nxt
        return out
    def render(self, n):                                  # called by the sound card
        if not self.playing or not self.lock.acquire(False):
            return np.zeros((n, 2), np.float32)
        try:
            out = self._mix(n)
            if self.pos >= self.length: self.playing = False; self.pos = 0
            return out
        finally:
            self.lock.release()
    def export(self, path):                               # save the full mix, 24-bit WAV
        self.playing = False
        with self.lock:
            keep = (self.pos, self.loop)
            self.reset(); self.pos = 0; self.loop = False; chunks = []
            while self.pos < self.length + 3 * self.sr:   # +3 s for the echo tail
                chunks.append(self._mix(8192))
            sf.write(path, np.concatenate(chunks), self.sr, subtype="PCM_24")
            self.pos, self.loop = keep; self.reset()

# ---------- the 10 instruments ----------
# stem file -> [(instrument name, cut Hz to the NEXT instrument; None = the rest)]
STEMS = {
    "vocals": [("Vocals", None)],
    "drums":  [("Kick", 150), ("Snare+Toms", 5000), ("HiHat+Cymbals", None)],
    "bass":   [("Bass", None)],
    "guitar": [("Guitar", None)],
    "piano":  [("Piano 1 (echo)", 300), ("Piano 2 (pluck)", None)],
    "other":  [("Other low", 800), ("Other high", None)],
}
# ONE song only -> 10 instrument rows. Each is the frequency range where that instrument mostly lives.
# (name, cut Hz to the NEXT row). You can rename rows or change the numbers.
BANDS = [("Kick / Sub", 80), ("Bass guitar", 250), "piano":  [("Piano 1 (echo)", 300), ("Piano 2 (pluck)", None)],
         ("Guitar", 2000), ("Vocals (clarity)", 4000), ("Snare / Crack", 6500), ("Strings / Other", 10000),
         ("Hi-hat", 14000), ("Cymbals / Air", None)]

def lowpass0(x, sr, fc):   # zero-phase, steep (48 dB/octave) low-pass, so "rest = x - low" is a clean high-pass
    c = np.array([lpf(sr, fc, 0.5412), lpf(sr, fc, 1.3066)], np.float32); st = np.zeros((2, 4), np.float32)
    y = x.copy(); LIB.eq_run(P(y), len(y), P(c), P(st), 2)
    y = np.ascontiguousarray(y[::-1]); st2 = np.zeros((2, 4), np.float32)
    LIB.eq_run(P(y), len(y), P(c), P(st2), 2)
    return np.ascontiguousarray(y[::-1])

def split(x, sr, edges):   # cut a sound at the edges (Hz); the parts always add back to the original
    if not edges: return [x]
    parts = []; rest = x.copy()
    for fc in edges:
        band = lowpass0(rest, sr, fc); rest -= band; parts.append(band)
    parts.append(rest)
    return parts

class Group:   # one stem file = one or more instruments
    def __init__(self, spec, x, sr):
        self.sr = sr; self.edges = [e for _, e in spec if e]
        self.tracks = [Track(n, p) for (n, _), p in zip(spec, split(x, sr, self.edges))]
    def resplit(self, i, hz, lock):   # move one cut point, keep every EQ setting
        e = self.edges
        lo = e[i - 1] * 1.2 if i else 20; hi = e[i + 1] / 1.2 if i + 1 < len(e) else 0.45 * self.sr
        e[i] = max(lo, min(hi, hz))
        x = self.tracks[0].data.copy()
        for t in self.tracks[1:]: x += t.data
        parts = split(x, self.sr, e)
        with lock:
            for t, p in zip(self.tracks, parts): t.data = p

def load_groups(paths):
    files = {}
    for p in paths:
        x, sr = sf.read(p, always_2d=True, dtype="float32")
        if x.shape[1] == 1: x = np.repeat(x, 2, axis=1)
        files[os.path.splitext(os.path.basename(p))[0]] = (np.ascontiguousarray(x[:, :2]), sr)
    if len({v[1] for v in files.values()}) > 1: raise ValueError("All files must have the same sample rate.")
    sr = next(iter(files.values()))[1]
    if len(files) == 1: return [Group(BANDS, next(iter(files.values()))[0], sr)], sr
    low = {k.lower(): k for k in files}
    order = [k for k in STEMS if k in low] + [k for k in files if k.lower() not in STEMS]
    groups = []
    for k in order:
        real = low.get(k, k)
        groups.append(Group(STEMS.get(k.lower(), [(real, None)]), files[real][0], sr))
    return groups, sr

def fmt(s): return "%d:%02d" % (int(s) // 60, int(s) % 60)

def setter(obj, name, k=None):
    def f(v):
        v = float(v)
        if k is None: setattr(obj, name, v)
        else: getattr(obj, name)[k] = v
        if name == "eq": obj.dirty = True
    return f

# ---------- window ----------
class App:
    def __init__(self, root):
        self.root = root; root.title("Music Studio"); self.eng = None; self.stream = None; self.drag = False
        top = tk.Frame(root); top.pack(fill="x", padx=6, pady=4)
        tk.Button(top, text="Open", command=self.open).pack(side="left")
        self.pb = tk.Button(top, text="Play", width=6, command=self.toggle); self.pb.pack(side="left", padx=4)
        tk.Button(top, text="Stop", command=self.stop).pack(side="left")
        tk.Button(top, text="Set A", command=lambda: self.setloop("A")).pack(side="left", padx=(14, 0))
        tk.Button(top, text="Set B", command=lambda: self.setloop("B")).pack(side="left")
        self.loopv = tk.BooleanVar()
        tk.Checkbutton(top, text="Loop A-B", variable=self.loopv, command=self.loopchg).pack(side="left")
        self.ab = tk.Label(top, text="A 0:00  B 0:00"); self.ab.pack(side="left", padx=6)
        tk.Button(top, text="Save mix", command=self.save).pack(side="right")
        bar = tk.Frame(root); bar.pack(fill="x", padx=6)
        self.tl = tk.Label(bar, text="0:00 / 0:00", width=12); self.tl.pack(side="left")
        self.seek = ttk.Scale(bar, from_=0, to=1); self.seek.pack(side="left", fill="x", expand=True)
        self.seek.bind("<ButtonPress-1>", self.seekmove); self.seek.bind("<B1-Motion>", self.seekmove)
        self.seek.bind("<ButtonRelease-1>", self.seekdone)
        mid = tk.Frame(root); mid.pack(fill="x", padx=6, pady=6)
        self.cv = tk.Canvas(mid, highlightthickness=0, width=900, height=300)
        vs = tk.Scrollbar(mid, orient="vertical", command=self.cv.yview)
        self.cv.configure(yscrollcommand=vs.set); self.cv.pack(side="left"); vs.pack(side="right", fill="y")
        self.body = tk.Frame(self.cv); self.cv.create_window((0, 0), window=self.body, anchor="nw")
        self.body.bind("<Configure>", self.fit)
        self.sp = tk.LabelFrame(root, text="Cut points between instruments (Hz): move, then release the mouse")
        self.sp.pack(fill="x", padx=6, pady=2)
        mf = tk.LabelFrame(root, text="Master"); mf.pack(fill="x", padx=6, pady=4); self.msl = {}
        for text, name, hi, init in [("Volume", "master", 1.5, 1.0), ("Echo level", "echo_level", 1, 0.5), ("Echo size", "room", 1, 0.6)]:
            tk.Label(mf, text=text).pack(side="left", padx=(8, 2))
            s = tk.Scale(mf, from_=0, to=hi, resolution=0.05, orient="horizontal", length=120,
                         command=lambda v, n=name: self.eng and setattr(self.eng, n, float(v)))
            s.set(init); s.pack(side="left"); self.msl[name] = s
        tk.Label(root, text="Tip: double-click a slider to reset it.  Pick ONE song = 10 instrument rows (frequency ranges).  Pick the 6 stem files = real separation.").pack(pady=2)
        root.protocol("WM_DELETE_WINDOW", self.quit); self.tick()

    def fit(self, e=None):   # window never taller than the screen; use the scroll bar if needed
        self.cv.configure(scrollregion=self.cv.bbox("all"), width=self.body.winfo_reqwidth(),
                          height=min(self.body.winfo_reqheight(), max(200, self.root.winfo_screenheight() - 360)))

    def cb(self, out, frames, t, status):
        out[:] = self.eng.render(frames)
    def closeaudio(self):
        if self.stream: self.stream.stop(); self.stream.close(); self.stream = None
        if self.eng: self.eng.close(); self.eng = None
    def quit(self):
        self.closeaudio(); self.root.destroy()

    def open(self):
        paths = filedialog.askopenfilenames(title="ONE song, or MANY stem files",
                                            filetypes=[("Audio", "*.wav *.flac *.mp3 *.ogg")])
        if not paths: return
        self.root.title("Loading... please wait"); self.root.update_idletasks()
        try: groups, sr = load_groups(paths)
        except Exception as ex: self.root.title("Music Studio"); messagebox.showerror("Error", str(ex)); return
        self.root.title("Music Studio")
        tracks = [t for g in groups for t in g.tracks]
        self.closeaudio(); self.groups = groups; self.eng = Engine(tracks, sr)
        for n, s in self.msl.items(): setattr(self.eng, n, s.get())
        self.stream = sd.OutputStream(samplerate=sr, channels=2, dtype="float32", blocksize=2048,
                                      latency="high", callback=self.cb)
        self.stream.start(); self.seek.configure(to=self.eng.length / sr)
        self.loopv.set(False); self.loopchg(); self.build(groups)

    def slider(self, r, c, lo, hi, res, setf):
        s = tk.Scale(self.body, from_=lo, to=hi, resolution=res, orient="horizontal", length=84,
                     width=10, font=("Segoe UI", 7), command=setf)
        s.set(0); s.grid(row=r, column=c)
        s.bind("<Double-Button-1>", lambda e, s=s: (s.set(0), "break")[1])

    def build(self, groups):
        for w in self.body.winfo_children(): w.destroy()
        for w in self.sp.winfo_children(): w.destroy()
        heads = ["Volume dB", "Pan", "60 Hz", "250 Hz", "1 kHz", "4 kHz", "12 kHz", "Comp", "Echo"]
        for c, h in enumerate(heads): tk.Label(self.body, text=h).grid(row=0, column=c + 2)
        r = 0
        for g in groups:
            for t in g.tracks:
                r += 1
                tk.Label(self.body, text=t.name, width=16, anchor="w", font=("Segoe UI", 10, "bold")).grid(row=r, column=0)
                f = tk.Frame(self.body); f.grid(row=r, column=1)
                for text, attr in (("M", "mute"), ("S", "solo")):
                    v = tk.BooleanVar()
                    tk.Checkbutton(f, text=text, indicatoron=False, width=2, variable=v,
                                   command=lambda t=t, a=attr, v=v: setattr(t, a, v.get())).pack(side="left")
                self.slider(r, 2, -30, 12, 0.5, setter(t, "gain"))
                self.slider(r, 3, -1, 1, 0.05, setter(t, "pan"))
                for k in range(5): self.slider(r, 4 + k, -12, 12, 0.5, setter(t, "eq", k))
                self.slider(r, 9, 0, 1, 0.05, setter(t, "comp"))
                self.slider(r, 10, 0, 1, 0.05, setter(t, "echo"))
                if t.name.startswith("Piano 1"): self.body.grid_slaves(row=r, column=10)[0].set(0.6)
        n = 0
        for g in groups:
            for i, e in enumerate(g.edges):
                s = tk.Scale(self.sp, from_=max(10, int(e / 25) * 10), to=int(e / 4) * 10, resolution=10, orient="horizontal",
                             length=170, font=("Segoe UI", 8), label="%s | %s" % (g.tracks[i].name, g.tracks[i + 1].name))
                s.set(e); s.grid(row=n // 5, column=n % 5, padx=4); n += 1
                s.bind("<ButtonRelease-1>", lambda ev, g=g, i=i, s=s: self.cut(g, i, s))

    def cut(self, g, i, s):
        if not self.eng: return
        self.root.title("Splitting... please wait"); self.root.update_idletasks()
        g.resplit(i, s.get(), self.eng.lock); s.set(g.edges[i]); self.root.title("Music Studio")

    def toggle(self):
        if self.eng: self.eng.playing = not self.eng.playing
    def stop(self):
        if self.eng: self.eng.playing = False; self.eng.pos = 0
    def seekmove(self, e):
        self.drag = True
        self.seek.set(max(0, min(1, e.x / max(1, self.seek.winfo_width()))) * float(self.seek.cget("to")))
        return "break"
    def seekdone(self, e):
        if self.eng: self.eng.seek(self.seek.get())
        self.drag = False
    def setloop(self, which):
        e = self.eng
        if not e: return
        if which == "A": e.A = e.pos
        else: e.B = e.pos
        self.loopchg()
    def loopchg(self):
        e = self.eng
        if not e: self.ab.config(text="A 0:00  B 0:00"); return
        ok = e.B - e.A >= e.MINLOOP
        e.loop = bool(self.loopv.get() and ok)
        if self.loopv.get() and not ok: self.loopv.set(False)
        self.ab.config(text="A %s  B %s%s" % (fmt(e.A / e.sr), fmt(e.B / e.sr), "" if ok else "  (B must be after A)"))
    def save(self):
        if not self.eng: return
        p = filedialog.asksaveasfilename(defaultextension=".wav", initialfile="mix_HD.wav", filetypes=[("WAV 24-bit", "*.wav")])
        if not p: return
        self.root.title("Saving... please wait"); self.root.update_idletasks()
        try: self.eng.export(p); messagebox.showinfo("Saved", p)
        except Exception as ex: messagebox.showerror("Error", str(ex))
        self.root.title("Music Studio")
    def tick(self):
        e = self.eng
        if e:
            if not self.drag: self.seek.set(e.pos / e.sr)
            self.tl.config(text="%s / %s" % (fmt(e.pos / e.sr), fmt(e.length / e.sr)))
            self.pb.config(text="Pause" if e.playing else "Play")
        self.root.after(100, self.tick)

if __name__ == "__main__":
    root = tk.Tk(); App(root); root.mainloop()
