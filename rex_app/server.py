#!/usr/bin/env python3
"""Rex App: a local, fully offline chat and train-on-your-files app for Rex.

Standard library HTTP server + single-page UI on 127.0.0.1. Rex is driven through its CLI
(training, --info) or imported read-only by rex_app/worker.py (streaming generation).
Rex itself is never modified. Nothing is uploaded and there is no telemetry.
"""
import argparse
import json
import mimetypes
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
STATIC_DIR = APP_DIR / "static"
WORKER = APP_DIR / "worker.py"
VERSION = "0.1.0"

# 8T shard layout (same constants as Rex)
T8_LAYERS = 16
T8_SHARDS_PER_LAYER = 10
T8_SHARD_BYTES = 6_291_456_000
T8_TOTAL_SHARDS = T8_LAYERS * T8_SHARDS_PER_LAYER
PRESETS = ("small", "medium", "8t")
LEGACY_WIN_DIR = r"C:\max-param-model-8T"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

STEP_RE = re.compile(r"^\s*step (\d+): train_loss=([0-9.eE+-]+|nan)(.*)$")
EVAL_RE = re.compile(r"eval_train=([0-9.eE+-]+|nan)")
VAL_RE = re.compile(r"val_loss=([0-9.eE+-]+|nan)")
TIME_RE = re.compile(r"\|\s*([0-9.]+)s\s*$")
FLIP_RE = re.compile(r"flipped_1bit_weights=(\d+)")


def is_windows():
    return os.name == "nt"


def default_home():
    env = os.environ.get("REX_APP_HOME")
    if env:
        return Path(env).expanduser()
    return ROOT_DIR / "rex-app-data"


class Config:
    def __init__(self, home: Path):
        self.home = home
        self.path = home / "config.json"
        self.lock = threading.Lock()
        self.data = {"rex_dir": "", "data_dir": "", "python": ""}
        if self.path.is_file():
            try:
                self.data.update(json.loads(self.path.read_text(encoding="utf-8")))
            except Exception:
                pass

    def save(self):
        self.home.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    @property
    def checkpoints_dir(self):
        return self.home / "checkpoints"

    @property
    def presets_dir(self):
        return self.home / "presets"


def rex_has_presets(p: Path) -> bool:
    """True if p/model.py is a Rex new enough for Rex App (has --preset and --train-dir)."""
    try:
        src = (p / "model.py").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return "--train-dir" in src and "--preset" in src


def detect_rex_dir(cfg: Config):
    """Return (path or None, how)."""
    cands = []
    if cfg.data.get("rex_dir"):
        cands.append((Path(cfg.data["rex_dir"]).expanduser(), "saved setting"))
    if os.environ.get("REX_APP_REX"):
        cands.append((Path(os.environ["REX_APP_REX"]).expanduser(), "REX_APP_REX"))
    if cfg.data.get("data_dir"):
        cands.append((Path(cfg.data["data_dir"]).expanduser(), "data dir"))
    if is_windows() or Path(LEGACY_WIN_DIR).exists():
        cands.append((Path(LEGACY_WIN_DIR), r"C:\max-param-model-8T"))
    cands += [(ROOT_DIR.parent / "rex", "sibling ../rex"), (ROOT_DIR / "rex", "./rex"),
              (Path.cwd() / "rex", "./rex in current folder"), (Path.cwd(), "current folder")]
    for p, how in cands:
        try:
            if (p / "model.py").is_file() and rex_has_presets(p):
                return p.resolve(), how
        except OSError:
            pass
    return None, None


def detect_data_dir(cfg: Config):
    if cfg.data.get("data_dir"):
        return Path(cfg.data["data_dir"]).expanduser(), "saved setting"
    if os.environ.get("REX_DIR"):
        return Path(os.environ["REX_DIR"]).expanduser(), "REX_DIR"
    legacy = Path(LEGACY_WIN_DIR)
    if legacy.exists():
        return legacy, r"auto-detected C:\max-param-model-8T"
    rex, _ = detect_rex_dir(cfg)
    if rex and (rex / "shards").is_dir():
        return rex, "Rex checkout with shards/"
    return Path.cwd() / "rex-model", "Rex default ./rex-model"


def shard_health(base: Path, layers, per_layer, shard_bytes):
    sd = base / "shards"
    present = ok = wrong = 0
    total_bytes = 0
    bad = []
    for l in range(layers):
        for s in range(per_layer):
            p = sd / f"layer_{l:02d}_shard_{s:02d}.bin"
            try:
                st = p.stat()
            except OSError:
                continue
            present += 1
            total_bytes += st.st_size
            if st.st_size == shard_bytes:
                ok += 1
            else:
                wrong += 1
                if len(bad) < 10:
                    bad.append({"name": p.name, "bytes": st.st_size})
    expected = layers * per_layer
    return {"shards_dir": str(sd), "exists": sd.is_dir(), "expected": expected, "present": present,
            "right_size": ok, "wrong_size": wrong, "missing": expected - present,
            "bytes": total_bytes, "expected_bytes": expected * shard_bytes,
            "shard_bytes": shard_bytes, "wrong_examples": bad, "complete": ok == expected}


PRESET_LAYOUT = {"small": (4, 1), "medium": (8, 1)}


def preset_shard_bytes(preset):
    if preset == "small":
        return 4 * 3 * (128 * 512 // 8)
    return 4 * 3 * (384 * 1024 // 8)


def parse_info(text):
    out = {}
    pats = {
        "device": r"^Device:\s+(.*)$",
        "architecture": r"^Architecture:\s+(.*)$",
        "routing": r"^MoE Routing:\s+(.*)$",
        "params_1bit": r"^1-bit MoE Params:\s+([\d,]+)",
        "params_dense": r"^FP32 Dense Params:\s+([\d,]+)",
        "params_total": r"^GRAND TOTAL PARAMS:\s+([\d,]+)",
        "active_per_token": r"^Active Params / Token:\s+([\d,]+)",
        "shard_storage": r"^Shard Storage:\s+(.*)$",
    }
    for k, p in pats.items():
        m = re.search(p, text, re.M)
        if m:
            v = m.group(1).strip()
            out[k] = int(v.replace(",", "")) if k.startswith(("params", "active")) else v
    return out


def read_meta(ckpt: Path):
    try:
        return json.loads((ckpt / "meta.json").read_text(encoding="utf-8"))
    except Exception:
        return None


class App:
    def __init__(self, home: Path):
        self.cfg = Config(home)
        self.home = home
        self.lock = threading.Lock()
        self.train = None  # dict with process state
        self.gen_procs = set()
        self.cuda_cache = None

    # ---------- helpers ----------
    def python(self):
        return self.cfg.data.get("python") or sys.executable

    def rex_dir(self):
        p, how = detect_rex_dir(self.cfg)
        return p

    def env(self):
        e = dict(os.environ)
        e["PYTHONUNBUFFERED"] = "1"
        e["PYTHONIOENCODING"] = "utf-8"
        # The app decides the data dir explicitly; don't let an inherited REX_DIR redirect small/medium.
        e.pop("REX_DIR", None)
        return e

    def preset_dir(self, preset):
        return self.cfg.presets_dir / preset

    def data_dir(self):
        return detect_data_dir(self.cfg)[0]

    def cuda_info(self):
        if self.cuda_cache is not None:
            return self.cuda_cache
        code = ("import json\ntry:\n import torch\n ok=torch.cuda.is_available()\n"
                " print(json.dumps({'torch': torch.__version__, 'cuda': bool(ok), 'name': torch.cuda.get_device_name(0) if ok else None}))\n"
                "except Exception as e:\n print(json.dumps({'torch': None, 'cuda': False, 'name': None}))\n")
        try:
            r = subprocess.run([self.python(), "-c", code], capture_output=True, text=True, timeout=120)
            info = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:
            info = {"torch": None, "cuda": False, "name": None}
        self.cuda_cache = info
        return info

    def checkpoint_path(self, name):
        if not name or not NAME_RE.match(name):
            raise ValueError("checkpoint name must be 1-64 letters, digits, '.', '_' or '-'")
        return self.cfg.checkpoints_dir / name

    def resolve_checkpoint(self, ref):
        """ref: '' / None = no checkpoint; a managed name; or 'path:<absolute path>'."""
        if not ref:
            return None
        if ref.startswith("path:"):
            p = Path(ref[5:]).expanduser()
            if not (p / "dense_weights.npz").is_file():
                raise ValueError(f"no dense_weights.npz in {p}")
            return p
        return self.checkpoint_path(ref)

    def list_checkpoints(self):
        out = []
        roots = [self.cfg.checkpoints_dir]
        dd = self.data_dir()
        if (dd / "checkpoints").is_dir():
            roots.append(dd / "checkpoints")
        rex = self.rex_dir()
        for base in {Path.cwd(), ROOT_DIR, rex} - {None}:
            if (base / "rex-ckpt").is_dir():
                roots.append(base / "rex-ckpt")
        seen = set()
        for root in roots:
            if not root.is_dir():
                continue
            cands = [root] if (root / "meta.json").is_file() else sorted(p for p in root.iterdir() if p.is_dir())
            for c in cands:
                rp = str(c.resolve())
                if rp in seen or not (c / "dense_weights.npz").is_file():
                    continue
                seen.add(rp)
                meta = read_meta(c) or {}
                managed = c.parent.resolve() == self.cfg.checkpoints_dir.resolve()
                size = sum(f.stat().st_size for f in c.iterdir() if f.is_file())
                shards_dir = meta.get("shards_dir")
                out.append({
                    "ref": c.name if managed else "path:" + str(c),
                    "name": c.name, "path": str(c), "managed": managed,
                    "preset": meta.get("preset"), "step": meta.get("step"),
                    "saved_at": meta.get("saved_at"), "train_loss_last": meta.get("train_loss_last"),
                    "total_1bit_flips": meta.get("total_1bit_flips"),
                    "shards_dir": shards_dir, "shards_exist": bool(shards_dir and Path(shards_dir).is_dir()),
                    "has_optimizer": (c / "optimizer.npz").is_file(), "bytes": size,
                    "mtime": c.stat().st_mtime,
                })
        out.sort(key=lambda x: x["mtime"], reverse=True)
        return out

    # ---------- info ----------
    def run_info(self, preset):
        rex = self.rex_dir()
        if not rex:
            raise RuntimeError("Rex checkout not found. Set the path to Rex on the Setup page.")
        cmd = [self.python(), "-u", str(rex / "model.py"), "--info", "--preset", preset, "--device", "cpu"]
        cwd = str(self.home)
        scratch = None
        if preset == "8t":
            cmd += ["--dir", str(self.data_dir())]
        else:
            pd = self.preset_dir(preset)
            existing = shard_health(pd, *PRESET_LAYOUT[preset], preset_shard_bytes(preset))
            if existing["right_size"] == existing["expected"]:
                cmd += ["--dir", str(pd)]
            else:
                # Rex's --info creates missing small/medium shards. Model info must only read,
                # so run it in a scratch folder and delete the scratch shards afterwards.
                scratch = self.home / "scratch-info" / preset
                if scratch.exists():
                    shutil.rmtree(scratch)
                scratch.mkdir(parents=True, exist_ok=True)
                cmd += ["--dir", str(scratch)]
                cwd = str(scratch)
        self.home.mkdir(parents=True, exist_ok=True)
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               cwd=cwd, env=self.env(), timeout=600)
        finally:
            if scratch is not None and scratch.parent.exists():
                shutil.rmtree(scratch.parent, ignore_errors=True)
        text = (r.stdout or "") + (("\n" + r.stderr) if r.stderr else "")
        return {"preset": preset, "command": " ".join(cmd), "returncode": r.returncode,
                "raw": text.strip(), "parsed": parse_info(text)}

    def model_info(self):
        presets = {}
        for p in PRESETS:
            try:
                presets[p] = self.run_info(p)
            except Exception as e:
                presets[p] = {"preset": p, "error": str(e)}
        dd = self.data_dir()
        health = shard_health(dd, T8_LAYERS, T8_SHARDS_PER_LAYER, T8_SHARD_BYTES)
        health["data_dir"] = str(dd)
        health["dense_weights"] = (dd / "dense_weights.npz").is_file()
        small = {}
        for p in ("small", "medium"):
            small[p] = shard_health(self.preset_dir(p), *PRESET_LAYOUT[p], preset_shard_bytes(p))
        return {"presets": presets, "shards_8t": health, "preset_shards": small}

    # ---------- setup ----------
    def setup_info(self):
        rex, how = detect_rex_dir(self.cfg)
        dd, dhow = detect_data_dir(self.cfg)
        legacy = Path(LEGACY_WIN_DIR)
        return {
            "version": VERSION,
            "config": self.cfg.data,
            "home": str(self.home),
            "rex_dir": str(rex) if rex else None, "rex_dir_source": how,
            "rex_ok": bool(rex and rex_has_presets(rex)),
            "data_dir": str(dd), "data_dir_source": dhow,
            "legacy_windows_dir": LEGACY_WIN_DIR, "legacy_windows_dir_exists": legacy.exists(),
            "platform": platform.platform(), "os": platform.system(), "python": self.python(),
            "python_version": platform.python_version(),
            "cuda": self.cuda_info(),
            "checkpoints_dir": str(self.cfg.checkpoints_dir),
        }

    def save_setup(self, body):
        with self.cfg.lock:
            for k in ("rex_dir", "data_dir", "python"):
                if k in body:
                    self.cfg.data[k] = str(body[k] or "").strip()
            self.cfg.save()
        self.cuda_cache = None
        return self.setup_info()

    # ---------- training ----------
    def train_status(self, since=0):
        t = self.train
        if not t:
            return {"state": "idle", "log": [], "points": [], "log_len": 0}
        with t["lock"]:
            rc = t["proc"].poll()
            if rc is not None and t["state"] in ("running", "stopping"):
                t["state"] = "stopped" if t["stop_requested"] else ("finished" if rc == 0 else "failed")
                t["returncode"] = rc
                t["ended"] = t.get("ended") or time.time()
            log = t["log"]
            return {"state": t["state"], "returncode": t.get("returncode"), "params": t["params"],
                    "command": t["command"], "started": t["started"], "ended": t.get("ended"),
                    "log": log[since:], "log_len": len(log), "points": t["points"],
                    "checkpoint": t["params"]["checkpoint"], "last_saved_step": (read_meta(Path(t["checkpoint_path"])) or {}).get("step")}

    def start_training(self, body):
        rex = self.rex_dir()
        if not rex:
            raise ValueError("Rex checkout not found. Set the path to Rex on the Setup page.")
        with self.lock:
            st = self.train_status()
            if st["state"] in ("running", "stopping"):
                raise ValueError("a training run is already in progress")
            preset = body.get("preset") or "small"
            if preset not in PRESETS:
                raise ValueError("preset must be small, medium or 8t")
            folder = str(body.get("folder") or "").strip()
            if not folder or not Path(folder).expanduser().exists():
                raise ValueError(f"training folder or file not found: {folder!r}")
            folder = str(Path(folder).expanduser().resolve())
            name = str(body.get("checkpoint") or "").strip()
            ckpt = self.checkpoint_path(name)
            mode = body.get("mode") or "auto"  # auto = resume if present, fresh = start over
            device = body.get("device") or "auto"
            if device not in ("auto", "cpu", "cuda"):
                raise ValueError("device must be auto, cpu or cuda")
            steps = int(body.get("steps") or 100)
            if steps < 1:
                raise ValueError("steps must be at least 1")
            batch = int(body.get("batch_size") or 4)
            seq_len = int(body.get("seq_len") or 128)
            save_every = int(body.get("save_every") if body.get("save_every") not in (None, "") else 10)
            lr = body.get("lr")
            if preset == "8t":
                if not body.get("confirm_8t"):
                    raise PermissionError("8t training flips 1-bit weights in the 8T shard files on disk. "
                                          "Tick the confirmation box to start an 8t training run.")
                h = shard_health(self.data_dir(), T8_LAYERS, T8_SHARDS_PER_LAYER, T8_SHARD_BYTES)
                if not h["complete"]:
                    raise ValueError(f"only {h['right_size']} of {h['expected']} 8T shards are present at the right size in {h['shards_dir']}")
            exists = (ckpt / "meta.json").is_file()
            if exists and mode == "fresh" and not body.get("confirm_fresh"):
                raise PermissionError(f"checkpoint {name} already exists; starting fresh ignores it. Confirm to continue.")
            cmd = [self.python(), "-u", str(rex / "model.py"), "--preset", preset,
                   "--train-dir", folder, "--checkpoint", str(ckpt), "--steps", str(steps),
                   "--batch-size", str(batch), "--seq-len", str(seq_len), "--save-every", str(max(0, save_every)),
                   "--device", device]
            if lr not in (None, ""):
                cmd += ["--lr", str(float(lr))]
            if mode == "fresh":
                cmd.append("--fresh")
            elif mode == "resume":
                cmd.append("--resume")
            if preset == "8t":
                cmd += ["--dir", str(self.data_dir())]
            else:
                pd = self.preset_dir(preset)
                pd.mkdir(parents=True, exist_ok=True)
                cmd += ["--dir", str(pd)]
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            kw = {}
            if is_windows():
                kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                kw["start_new_session"] = True
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    cwd=str(self.home), env=self.env(), text=True, encoding="utf-8",
                                    errors="replace", bufsize=1, **kw)
            t = {"proc": proc, "lock": threading.Lock(), "state": "running", "log": [], "points": [],
                 "stop_requested": False, "started": time.time(), "checkpoint_path": str(ckpt),
                 "command": subprocess.list2cmdline(cmd) if is_windows() else " ".join(cmd),
                 "params": {"preset": preset, "folder": folder, "checkpoint": name, "steps": steps,
                            "batch_size": batch, "seq_len": seq_len, "save_every": save_every,
                            "lr": lr, "device": device, "mode": mode, "resumed_existing": exists and mode != "fresh"}}
            self.train = t
            threading.Thread(target=self._pump, args=(t,), daemon=True).start()
        return self.train_status()

    def _pump(self, t):
        proc = t["proc"]
        for line in proc.stdout:
            line = line.rstrip("\r\n")
            with t["lock"]:
                t["log"].append(line)
                m = STEP_RE.match(line)
                if m:
                    rest = m.group(3)
                    pt = {"step": int(m.group(1)), "train_loss": float(m.group(2))}
                    e = EVAL_RE.search(rest)
                    v = VAL_RE.search(rest)
                    tm = TIME_RE.search(rest)
                    fl = FLIP_RE.search(rest)
                    if e:
                        pt["eval_train"] = float(e.group(1))
                    if v:
                        pt["val_loss"] = float(v.group(1))
                    if tm:
                        pt["s"] = float(tm.group(1))
                    if fl:
                        pt["flips"] = int(fl.group(1))
                    t["points"].append(pt)
        proc.wait()
        with t["lock"]:
            if t["state"] in ("running", "stopping"):
                t["state"] = "stopped" if t["stop_requested"] else ("finished" if proc.returncode == 0 else "failed")
            t["returncode"] = proc.returncode
            t["ended"] = time.time()

    def stop_training(self):
        t = self.train
        if not t or t["proc"].poll() is not None:
            return self.train_status()
        with t["lock"]:
            t["stop_requested"] = True
            t["state"] = "stopping"
            t["log"].append("[rex-app] stop requested; the run ends at its last saved checkpoint")
        proc = t["proc"]
        try:
            if is_windows():
                proc.terminate()
            else:
                os.killpg(proc.pid, signal.SIGTERM)
        except Exception:
            proc.terminate()

        def killer():
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    if is_windows():
                        proc.kill()
                    else:
                        os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
        threading.Thread(target=killer, daemon=True).start()
        return self.train_status()

    # ---------- checkpoints ----------
    def delete_checkpoint(self, name):
        p = self.checkpoint_path(name)
        if self.train and self.train["params"]["checkpoint"] == name and self.train["proc"].poll() is None:
            raise ValueError("this checkpoint is being trained right now; stop training first")
        if not p.is_dir():
            raise ValueError(f"no managed checkpoint named {name}")
        shutil.rmtree(p)
        return {"deleted": name}

    def rename_checkpoint(self, name, new):
        p = self.checkpoint_path(name)
        q = self.checkpoint_path(new)
        if self.train and self.train["params"]["checkpoint"] == name and self.train["proc"].poll() is None:
            raise ValueError("this checkpoint is being trained right now; stop training first")
        if not p.is_dir():
            raise ValueError(f"no managed checkpoint named {name}")
        if q.exists():
            raise ValueError(f"a checkpoint named {new} already exists")
        p.rename(q)
        return {"renamed": name, "to": new}

    # ---------- generation ----------
    def gen_command(self, q):
        rex = self.rex_dir()
        if not rex:
            raise ValueError("Rex checkout not found. Set the path to Rex on the Setup page.")
        preset = q.get("preset") or ""
        if preset and preset not in PRESETS:
            raise ValueError("bad preset")
        ckpt = self.resolve_checkpoint(q.get("checkpoint") or "")
        device = q.get("device") or "auto"
        cmd = [self.python(), "-u", str(WORKER), "--rex", str(rex), "--prompt", q.get("prompt") or "",
               "--max-tokens", str(int(q.get("max_tokens") or 64)),
               "--temperature", str(float(q.get("temperature") or 0.8)), "--device", device]
        if preset:
            cmd += ["--preset", preset]
        if ckpt:
            cmd += ["--checkpoint", str(ckpt)]
        if q.get("seed") not in (None, ""):
            cmd += ["--seed", str(int(q.get("seed")))]
        eff = preset
        if ckpt and not eff:
            eff = (read_meta(ckpt) or {}).get("preset")
        eff = eff or "8t"
        if eff == "8t":
            cmd += ["--data-dir", str(self.data_dir())]
        else:
            pd = self.preset_dir(eff)
            pd.mkdir(parents=True, exist_ok=True)
            cmd += ["--preset-dir", str(pd)]
        return cmd

    # ---------- file browser ----------
    def browse(self, path):
        if not path:
            path = str(Path.home())
        p = Path(path).expanduser()
        if not p.is_dir():
            p = p.parent if p.parent.is_dir() else Path.home()
        dirs, files = [], []
        try:
            for c in sorted(p.iterdir(), key=lambda x: x.name.lower()):
                try:
                    if c.is_dir():
                        dirs.append(c.name)
                    else:
                        files.append(c.name)
                except OSError:
                    pass
        except PermissionError:
            pass
        roots = []
        if is_windows():
            for d in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                if Path(f"{d}:\\").exists():
                    roots.append(f"{d}:\\")
        return {"path": str(p), "parent": str(p.parent) if p.parent != p else None,
                "dirs": dirs[:2000], "files": files[:200], "roots": roots,
                "is_rex": (p / "model.py").is_file(), "has_shards": (p / "shards").is_dir()}

    def shutdown_children(self):
        if self.train and self.train["proc"].poll() is None:
            self.stop_training()


APP: App = None


class Handler(BaseHTTPRequestHandler):
    server_version = "RexApp/" + VERSION
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        if os.environ.get("REX_APP_VERBOSE"):
            super().log_message(fmt, *args)

    def _host_ok(self):
        host = (self.headers.get("Host") or "").split(":")[0].strip("[]").lower()
        return host in ("127.0.0.1", "localhost", "::1")

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8") or "{}")

    def _static(self, path):
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        f = (STATIC_DIR / rel).resolve()
        if STATIC_DIR.resolve() not in f.parents or not f.is_file():
            self._json({"error": "not found"}, 404)
            return
        data = f.read_bytes()
        ctype = mimetypes.guess_type(str(f))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript",):
            ctype += "; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self._host_ok():
            return self._json({"error": "forbidden host"}, 403)
        u = urlparse(self.path)
        q = {k: v[-1] for k, v in parse_qs(u.query, keep_blank_values=True).items()}
        try:
            if u.path == "/api/setup":
                return self._json(APP.setup_info())
            if u.path == "/api/info":
                return self._json(APP.model_info())
            if u.path == "/api/checkpoints":
                return self._json({"checkpoints": APP.list_checkpoints()})
            if u.path == "/api/train/status":
                return self._json(APP.train_status(int(q.get("since") or 0)))
            if u.path == "/api/browse":
                return self._json(APP.browse(q.get("path")))
            if u.path == "/api/generate":
                return self._generate(q)
            if u.path.startswith("/api/"):
                return self._json({"error": "not found"}, 404)
            return self._static(u.path)
        except (ValueError, PermissionError, RuntimeError) as e:
            return self._json({"error": str(e)}, 400)
        except BrokenPipeError:
            return
        except Exception as e:
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def do_POST(self):
        if not self._host_ok():
            return self._json({"error": "forbidden host"}, 403)
        u = urlparse(self.path)
        try:
            body = self._body()
            if u.path == "/api/setup":
                return self._json(APP.save_setup(body))
            if u.path == "/api/train/start":
                return self._json(APP.start_training(body))
            if u.path == "/api/train/stop":
                return self._json(APP.stop_training())
            if u.path == "/api/checkpoints/delete":
                return self._json(APP.delete_checkpoint(str(body.get("name") or "")))
            if u.path == "/api/checkpoints/rename":
                return self._json(APP.rename_checkpoint(str(body.get("name") or ""), str(body.get("new_name") or "")))
            return self._json({"error": "not found"}, 404)
        except PermissionError as e:
            return self._json({"error": str(e), "needs_confirmation": True}, 409)
        except (ValueError, RuntimeError) as e:
            return self._json({"error": str(e)}, 400)
        except Exception as e:
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def _generate(self, q):
        cmd = APP.gen_command(q)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                                env=APP.env(), text=True, encoding="utf-8", errors="replace", bufsize=1)
        APP.gen_procs.add(proc)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                self.wfile.write(b"data: " + line.encode("utf-8") + b"\n\n")
                self.wfile.flush()
            rc = proc.wait()
            if rc != 0:
                err = proc.stderr.read().strip()
                msg = err.splitlines()[-1] if err else f"generation exited with code {rc}"
                self.wfile.write(b"data: " + json.dumps({"type": "error", "message": msg}).encode() + b"\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            if proc.poll() is None:
                proc.terminate()
            APP.gen_procs.discard(proc)


def main(argv=None):
    global APP
    ap = argparse.ArgumentParser(description="Rex App: local offline chat and training app for Rex")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1, local only)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--rex", default=None, help="path to a Rex checkout (folder with model.py)")
    ap.add_argument("--data-dir", default=None, help="Rex 8T data dir (holds shards/), e.g. C:\\max-param-model-8T")
    ap.add_argument("--home", default=None, help="where Rex App keeps settings and checkpoints (default ./rex-app-data)")
    ap.add_argument("--no-browser", action="store_true", help="don't open a browser window")
    a = ap.parse_args(argv)
    home = Path(a.home).expanduser() if a.home else default_home()
    home.mkdir(parents=True, exist_ok=True)
    APP = App(home)
    changed = False
    if a.rex:
        APP.cfg.data["rex_dir"] = str(Path(a.rex).expanduser().resolve()); changed = True
    if a.data_dir:
        APP.cfg.data["data_dir"] = str(Path(a.data_dir).expanduser().resolve()); changed = True
    if changed:
        APP.cfg.save()
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    url = f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '') else a.host}:{srv.server_address[1]}/"
    info = APP.setup_info()
    print(f"Rex App {VERSION} on {url}")
    print(f"  Rex checkout: {info['rex_dir']} ({info['rex_dir_source']})")
    print(f"  8T data dir:  {info['data_dir']} ({info['data_dir_source']})")
    print(f"  App data:     {home}")
    print("  Local only: nothing is uploaded. Press Ctrl+C to stop.", flush=True)
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        APP.shutdown_children()
        srv.server_close()


if __name__ == "__main__":
    main()
