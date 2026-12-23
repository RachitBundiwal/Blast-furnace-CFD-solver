"""bf2d GUI: every input on the left, live residuals and monitors on the right.

Drives build/bf2d_run.exe; the solver itself is unchanged:
  Start     writes the form to <output>/gui_params.txt and runs --params on it
  Stop      drops a PAUSE file: the solver finishes the iteration, writes its
            results and a checkpoint (exit 5); a second press kills it
  Continue  --resume <output> --extra-iter <n>: carries on exactly
Run it with gui.bat (double-click) or:  python gui/bf2d_gui.py
"""
import csv, json, os, queue, subprocess, tempfile, threading, time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.backends._backend_tk import NavigationToolbar2Tk

CPP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(CPP, "build", "bf2d_run.exe")
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
NAN = float("nan")

# Parameter tabs: each starts at the first key of its block in --write-params order.
GROUPS = [("furnace_height", "Geometry"), ("blast_rate_Nm3_min", "Blast"), ("pci_rate_kg_tHM", "Coal"),
          ("coke_rate_kg_s", "Charge"), ("oc_ratio_center", "Burden"), ("lining_thickness", "Wall"),
          ("softening_temperature", "Cohesive zone / hearth"), ("dt", "Numerics"), ("log_every", "Output")]
TOP = {"output_dir", "case_name"}                      # set in the run box, not the tabs
MODES = {"Production from blast (default)": [], "Fixed charge": ["--fixed-charge"],
         "Close carbon balance": ["--close-carbon"], "Close thermal (hot-metal target)": ["--close-thermal"]}
# (label, key in the JSON iteration log, column in history.csv)
RES = [("Continuity", "res_continuity", "continuity"), ("Gas energy", "res_T_gas", "gas_energy"),
       ("Solid energy", "res_T_solid", "solid_energy"), ("Species", "res_species", "species"),
       ("Solid phases", "res_solid", "solid"), ("Energy transient", "energy_transient", "energy_transient")]
MON = [("Pressure drop", "bar", "dP_bar"), ("Top gas temperature", "°C", "T_top_gas_C"),
       ("Iron and slag leaving the floor", "°C", "T_floor_liq_C"), ("Gas utilisation η_CO", "%", "eta_CO_pct")]
EXIT = {0: "Converged", 4: "Finished without converging (iteration limit)", 5: "Stopped: checkpoint saved, Continue resumes it",
        2: "Bad input: see the console", 3: "Output folder not writable", 1: "Solver failure: see the console"}
SUFFIX = [("_Nm3_min", "Nm³/min"), ("_kg_tHM", "kg/tHM"), ("_kg_s", "kg/s"), ("_gpm3", "g/Nm³"), ("_ppm", "ppm"),
          ("_W_m2", "W/m²"), ("_W", "W"), ("_K", "K"), ("_pct", "%"), ("_m", "m")]


def unit(k):
    if k.endswith("temperature"): return "°C"
    if k == "top_pressure": return "bar"
    for s, u in SUFFIX:
        if k.endswith(s): return u
    if "fraction" in k or k.endswith("_frac") or k.endswith("_mass"): return "frac"
    if any(w in k for w in ("height", "radius", "diameter", "thickness", "elevation")): return "m"
    return "s" if k.endswith("dt") else ""


def label(k):
    for s, _ in SUFFIX:
        if k.endswith(s): k = k[: -len(s)]
    return k.replace("_", " ").capitalize()


def to_ui(k, v):                                       # file (SI) -> form
    try: x = float(v)
    except ValueError: return v
    if k.endswith("temperature"): x -= 273.15
    elif k == "top_pressure": x /= 1e5
    elif "." not in v and "e" not in v.lower(): return v
    return f"{x:.10g}"


def to_si(k, s):                                       # form -> file (SI)
    if k.endswith("temperature"): return repr(float(s) + 273.15)
    if k == "top_pressure": return repr(float(s) * 1e5)
    return s


def read_params(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0]
            if "=" in line:
                k, v = (s.strip() for s in line.split("=", 1))
                out[k] = v
    return out


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("bf2d  -  blast furnace solver")
        self.geometry("1500x900")
        self.proc, self.q, self.vars, self.kinds, self.canvases = None, queue.Queue(), {}, {}, []
        self.stopping, self.dirty, self.last_draw, self.t0, self.run_dir = False, False, 0.0, 0.0, ""
        self.data = self.empty()
        self.defaults = self.load_defaults()
        self.build()
        self.fill(self.defaults)
        self.bind_all("<MouseWheel>", self.wheel)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(200, self.poll)

    # ---- layout -------------------------------------------------------------
    def load_defaults(self):
        if not os.path.exists(EXE):
            messagebox.showerror("bf2d", f"Solver not found:\n{EXE}\nBuild it first (build.sh or run.bat).")
            raise SystemExit(1)
        path = os.path.join(tempfile.gettempdir(), "bf2d_gui_defaults.txt")
        subprocess.run([EXE, "--write-params", path], cwd=CPP, capture_output=True, creationflags=NOWIN)
        return read_params(path)

    def build(self):
        pw = ttk.PanedWindow(self, orient="horizontal")
        pw.pack(fill="both", expand=True)
        left, right = ttk.Frame(pw, padding=6), ttk.PanedWindow(pw, orient="vertical")
        pw.add(left, weight=0)
        pw.add(right, weight=1)

        run = ttk.LabelFrame(left, text="Run", padding=6)
        run.pack(fill="x")
        self.case, self.out, self.mode, self.more = (tk.StringVar() for _ in range(4))
        self.mode.set(next(iter(MODES)))
        self.more.set("5000")
        ttk.Label(run, text="Case name").grid(row=0, column=0, sticky="w")
        ttk.Entry(run, textvariable=self.case, width=28).grid(row=0, column=1, columnspan=3, sticky="we")
        ttk.Label(run, text="Output folder").grid(row=1, column=0, sticky="w")
        ttk.Entry(run, textvariable=self.out, width=28).grid(row=1, column=1, columnspan=2, sticky="we")
        ttk.Button(run, text="...", width=3, command=self.browse).grid(row=1, column=3)
        ttk.Label(run, text="Mode").grid(row=2, column=0, sticky="w")
        ttk.Combobox(run, textvariable=self.mode, values=list(MODES), state="readonly", width=30).grid(
            row=2, column=1, columnspan=3, sticky="we")
        quick = ttk.Frame(run)
        quick.grid(row=3, column=0, columnspan=4, sticky="w", pady=(4, 0))
        self.quick = quick

        btn = ttk.Frame(run)
        btn.grid(row=4, column=0, columnspan=4, sticky="we", pady=(8, 0))
        self.b_start = ttk.Button(btn, text="▶ Start", command=self.start)
        self.b_stop = ttk.Button(btn, text="■ Stop", command=self.stop)
        self.b_cont = ttk.Button(btn, text="⏵ Continue", command=self.cont)
        for b in (self.b_start, self.b_stop, self.b_cont): b.pack(side="left", padx=2)
        ttk.Label(btn, text="for").pack(side="left")
        ttk.Spinbox(btn, from_=100, to=1000000, increment=1000, textvariable=self.more, width=7).pack(side="left")
        ttk.Label(btn, text="more it").pack(side="left")
        files = ttk.Frame(run)
        files.grid(row=5, column=0, columnspan=4, sticky="we", pady=(4, 0))
        self.b_files = [ttk.Button(files, text=t, command=c) for t, c in
                        (("Load...", self.load), ("Save...", self.save), ("Defaults", lambda: self.fill(self.defaults)))]
        self.b_files.append(ttk.Button(files, text="Open results", command=self.open_results))
        for b in self.b_files: b.pack(side="left", padx=2)

        nb = ttk.Notebook(left)
        nb.pack(fill="both", expand=True, pady=(6, 0))
        starts, tab, row = dict(GROUPS), None, 0
        for k, v in self.defaults.items():
            if k in starts: tab, row = self.tab(nb, starts[k]), 0
            if k in TOP or tab is None: continue
            self.field(tab, row, k, v)
            row += 1
        # The most used inputs again in the run box: same variables, so both stay in step.
        for c, (k, t) in enumerate((("nr", "Mesh nr"), ("nz", "nz"), ("max_outer_iter", "Max it"),
                                    ("hot_metal_target_temperature", "HM target °C"))):
            ttk.Label(quick, text=t).grid(row=0, column=2 * c, padx=(0 if c == 0 else 6, 2))
            ttk.Entry(quick, textvariable=self.vars[k], width=6 if c < 3 else 7).grid(row=0, column=2 * c + 1)

        plots = ttk.Notebook(right)
        right.add(plots, weight=3)
        self.rfig = Figure(figsize=(8, 5), dpi=100)
        self.rax = self.rfig.add_subplot(111)
        self.rax.set_yscale("log", nonpositive="mask")
        self.rax.set_xlabel("Iteration")
        self.rax.set_ylabel("Residual")
        self.rax.grid(True, which="both", alpha=0.25)
        self.rlines = [self.rax.plot([], [], lw=1.3, label=n)[0] for n, _, _ in RES]
        self.tol = self.rax.axhline(1e-3, color="k", ls="--", lw=0.9, label="Residual tolerance")
        self.ttol = self.rax.axhline(0.03, color="0.4", ls=":", lw=1.1, label="Transient tolerance")
        self.rax.legend(loc="upper right", fontsize=8, ncol=2)
        self.mfig = Figure(figsize=(8, 5), dpi=100)
        self.maxes = [self.mfig.add_subplot(2, 2, i + 1) for i in range(4)]
        self.mlines = []
        for ax, (n, u, _) in zip(self.maxes, MON):
            ax.set_title(n, fontsize=9)
            ax.set_ylabel(u, fontsize=8)
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.25)
            self.mlines.append(ax.plot([], [], lw=1.2)[0])
        self.mfig.tight_layout()
        self.rcv, self.mcv = (self.figure_tab(plots, f, t) for f, t in ((self.rfig, "Residuals"), (self.mfig, "Monitors")))

        bottom = ttk.Frame(right)
        right.add(bottom, weight=1)
        self.status = tk.StringVar(value="Ready")
        ttk.Label(bottom, textvariable=self.status, anchor="w", font=("Segoe UI", 10, "bold")).pack(fill="x", padx=4)
        self.console = tk.Text(bottom, height=10, font=("Consolas", 9), wrap="none", state="disabled")
        sb = ttk.Scrollbar(bottom, command=self.console.yview)
        self.console.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.console.pack(fill="both", expand=True)
        self.buttons()

    def tab(self, nb, title):
        outer = ttk.Frame(nb)
        nb.add(outer, text=title)
        cv = tk.Canvas(outer, highlightthickness=0, width=390)
        sb = ttk.Scrollbar(outer, orient="vertical", command=cv.yview)
        inner = ttk.Frame(cv, padding=(4, 4))
        inner.bind("<Configure>", lambda _: cv.configure(scrollregion=cv.bbox("all")))
        cv.create_window((0, 0), window=inner, anchor="nw")
        cv.configure(yscrollcommand=sb.set)
        cv.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.canvases.append(cv)
        return inner

    def field(self, tab, row, k, v):
        var = tk.StringVar()
        self.vars[k] = var
        ttk.Label(tab, text=label(k)).grid(row=row, column=0, sticky="w", pady=1)
        if v in ("true", "false"):
            self.kinds[k] = "bool"
            ttk.Checkbutton(tab, variable=var, onvalue="true", offvalue="false").grid(row=row, column=1, sticky="w")
        else:
            self.kinds[k] = "num"
            ttk.Entry(tab, textvariable=var, width=14).grid(row=row, column=1, sticky="w", padx=4)
            ttk.Label(tab, text=unit(k), foreground="#666").grid(row=row, column=2, sticky="w")

    def figure_tab(self, nb, fig, title):
        f = ttk.Frame(nb)
        nb.add(f, text=title)
        cv = FigureCanvasTkAgg(fig, master=f)
        NavigationToolbar2Tk(cv, f).update()
        cv.get_tk_widget().pack(fill="both", expand=True)
        return cv

    def wheel(self, ev):                               # scroll the parameter list under the pointer
        w = self.winfo_containing(ev.x_root, ev.y_root)
        while w is not None and w not in self.canvases: w = w.master
        if isinstance(w, tk.Canvas): w.yview_scroll(-ev.delta // 120, "units")

    # ---- parameters ---------------------------------------------------------
    def fill(self, P):
        for k, v in P.items():
            if k in self.vars: self.vars[k].set(to_ui(k, v))
        self.case.set(P.get("case_name", self.case.get()))
        if "output_dir" in P: self.out.set(os.path.relpath(P["output_dir"], CPP) if os.path.isabs(P["output_dir"]) else P["output_dir"])

    def outdir(self):
        d = self.out.get().strip() or "output"
        return os.path.normpath(d if os.path.isabs(d) else os.path.join(CPP, d))

    def params(self):
        P = {}
        for k, var in self.vars.items():
            s = var.get().strip()
            if self.kinds[k] == "num":
                try: float(s)
                except ValueError: raise ValueError(f"{label(k)} ({k}): '{s}' is not a number")
                s = to_si(k, s)
            P[k] = s
        P["case_name"], P["output_dir"] = self.case.get().strip() or "bf2d_run", self.outdir()
        return P

    @staticmethod
    def write(path, P):
        with open(path, "w", encoding="utf-8") as f:
            f.write("# bf2d parameters from the GUI (SI units: K, Pa, m, kg/s)\n")
            f.writelines(f"{k} = {v}\n" for k, v in P.items())

    def load(self):
        f = filedialog.askopenfilename(title="Load parameters", initialdir=CPP,
                                       filetypes=[("Parameter files", "*.txt *.params"), ("All files", "*.*")])
        if not f: return
        P = read_params(f)
        self.fill(P)
        skipped = [k for k in P if k not in self.vars and k not in TOP]
        self.log(f"Loaded {f}" + (f" (unknown keys ignored: {', '.join(skipped)})" if skipped else "") + "\n")

    def save(self):
        try: P = self.params()
        except ValueError as e: return messagebox.showerror("bf2d", str(e))
        f = filedialog.asksaveasfilename(title="Save parameters", initialdir=CPP, defaultextension=".txt",
                                         filetypes=[("Parameter files", "*.txt")])
        if f: self.write(f, P); self.log(f"Saved {f}\n")

    def browse(self):
        d = filedialog.askdirectory(initialdir=CPP, title="Output folder")
        if d: self.out.set(os.path.relpath(d, CPP) if os.path.commonpath([os.path.abspath(d), CPP]) == CPP else d)

    def open_results(self):
        d = self.outdir()
        f = os.path.join(d, "plots.html")
        if not os.path.isdir(d): return messagebox.showinfo("bf2d", "No results in that folder yet.")
        os.startfile(f if os.path.exists(f) else d)

    # ---- run control --------------------------------------------------------
    def start(self):
        try: P = self.params()
        except ValueError as e: return messagebox.showerror("bf2d", str(e))
        out = P["output_dir"]
        if os.path.exists(os.path.join(out, "checkpoint.bf2d")) and not messagebox.askyesno(
                "bf2d", f"{out}\nalready holds a run. Overwrite it?\n(Continue resumes it instead.)"): return
        os.makedirs(out, exist_ok=True)
        pf = os.path.join(out, "gui_params.txt")
        self.write(pf, P)
        self.tol.set_ydata([float(P["convergence_rms"])] * 2)
        self.ttol.set_ydata([float(P["energy_transient_tol"])] * 2)
        self.data = self.empty()
        self.launch([EXE, "--params", pf] + MODES[self.mode.get()], out)

    def cont(self):
        out = self.outdir()
        if not os.path.exists(os.path.join(out, "checkpoint.bf2d")):
            return messagebox.showinfo("bf2d", f"No checkpoint in\n{out}\nStart a run first.")
        self.data = self.history(out)
        self.launch([EXE, "--resume", out, "--extra-iter", self.more.get().strip() or "5000"], out)

    def stop(self):
        if not self.proc: return
        if not self.stopping:
            open(os.path.join(self.run_dir, "PAUSE"), "w").close()
            self.stopping = True
            self.status.set("Stopping at the end of this iteration (press Stop again to kill)...")
        elif messagebox.askyesno("bf2d", "Kill the solver now? Nothing more will be saved."):
            self.proc.kill()

    def launch(self, cmd, out):
        self.log("\n> " + " ".join(f'"{c}"' if " " in c else c for c in cmd) + "\n")
        self.proc = subprocess.Popen(cmd, cwd=CPP, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                                     bufsize=1, creationflags=NOWIN)
        self.run_dir, self.stopping, self.t0, self.dirty = out, False, time.time(), True
        threading.Thread(target=self.reader, args=(self.proc,), daemon=True).start()
        self.status.set("Running...")
        self.buttons()

    def reader(self, p):
        for line in p.stdout: self.q.put(line)
        self.q.put(("exit", p.wait()))

    def buttons(self):
        run = self.proc is not None
        for b in [self.b_start, self.b_cont] + self.b_files[:3]: b.state(["disabled"] if run else ["!disabled"])
        self.b_stop.state(["!disabled"] if run else ["disabled"])

    def close(self):
        if self.proc:
            a = messagebox.askyesnocancel("bf2d", "A run is in progress.\nStop it and save a checkpoint before closing?\n"
                                                  "(No leaves it running without the window.)")
            if a is None: return
            if a:
                open(os.path.join(self.run_dir, "PAUSE"), "w").close()
                try: self.proc.wait(timeout=120)
                except subprocess.TimeoutExpired: pass
        self.destroy()

    # ---- live data ----------------------------------------------------------
    @staticmethod
    def empty():
        return {k: [] for k in ["it"] + [j for _, j, _ in RES] + [k for _, _, k in MON]}

    def history(self, out):                            # the saved run's curves, before continuing it
        D, f = self.empty(), os.path.join(out, "history.csv")
        if os.path.exists(f):
            with open(f, newline="") as fh:
                for r in csv.DictReader(fh):
                    D["it"].append(int(r["iteration"]))
                    for _, j, c in RES: D[j].append(float(r[c]))
                    for _, _, k in MON: D[k].append(float(r.get(k) or NAN))
        return D

    def poll(self):
        try:
            for _ in range(5000):
                item = self.q.get_nowait()
                if isinstance(item, tuple): self.finished(item[1])
                else: self.line(item)
        except queue.Empty:
            pass
        if self.dirty and time.time() - self.last_draw > 0.5: self.draw()
        self.after(200, self.poll)

    def line(self, s):
        d = None
        if s.startswith("{"):
            try: d = json.loads(s)
            except ValueError: pass
        if d is None: return self.log(s)
        if d.get("message") != "iteration":
            extra = ", ".join(f"{k}={v}" for k, v in d.items() if k not in ("time", "severity", "logger", "message"))
            return self.log(f"[{d.get('severity', '')}] {d.get('message', '')}  {extra}\n")
        D = self.data
        D["it"].append(d["it"])
        for _, j, _ in RES: D[j].append(d.get(j, NAN))
        for _, _, k in MON: D[k].append(d.get(k, NAN))
        self.dirty = True
        g = lambda k, f: f.format(d[k]) if k in d else "-"
        msg = (f"Iteration {d['it']}  ·  worst {d.get('res_worst', NAN):.2e}  ·  dP {g('dP_bar', '{:.3f}')} bar  ·  "
               f"T top {g('T_top_gas_C', '{:.0f}')} °C  ·  T floor {g('T_floor_liq_C', '{:.0f}')} °C  ·  "
               f"η_CO {g('eta_CO_pct', '{:.1f}')} %  ·  {time.time() - self.t0:.0f} s")
        self.status.set(msg)
        self.log(msg.replace("  ·  ", "  ") + "\n")

    def finished(self, code):
        self.proc = None
        msg = EXIT.get(code, f"Exited with code {code}")
        self.status.set(f"{msg}  ({time.time() - self.t0:.0f} s)")
        self.log(f"=== {msg} (exit {code}) ===\n")
        self.buttons()
        self.draw()

    def draw(self):
        D, x = self.data, self.data["it"]
        for (_, j, _), ln in zip(RES, self.rlines): ln.set_data(x, D[j])
        for (_, _, k), ax, ln in zip(MON, self.maxes, self.mlines):
            ln.set_data(x, D[k])
            ax.relim()
            ax.autoscale_view()
        self.rax.relim()
        self.rax.autoscale_view()
        self.rcv.draw_idle()
        self.mcv.draw_idle()
        self.dirty, self.last_draw = False, time.time()

    def log(self, s):
        c = self.console
        c.configure(state="normal")
        c.insert("end", s)
        if int(c.index("end-1c").split(".")[0]) > 5000: c.delete("1.0", "1000.0")
        c.configure(state="disabled")
        c.see("end")


if __name__ == "__main__":
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on scaled displays
    except Exception:
        pass
    App().mainloop()
