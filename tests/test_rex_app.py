"""Automated tests for Rex App against a real Rex checkout, using the small preset.

Set REX_APP_TEST_REX to the Rex checkout (folder with model.py). Default: ../rex-app-deps/rex
next to this repo, then ../rex.

    python -m unittest discover -s tests -v
"""
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def find_rex():
    env = os.environ.get("REX_APP_TEST_REX")
    cands = [Path(env)] if env else []
    cands += [REPO.parent / "rex-app-deps" / "rex", REPO.parent / "rex", REPO / "rex"]
    for c in cands:
        if (c / "model.py").is_file():
            return c.resolve()
    return None


REX = find_rex()


def tree_hash(root: Path):
    h = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts:
            h[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return h


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Client:
    def __init__(self, base):
        self.base = base

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=600) as r:
            return json.loads(r.read().decode())

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    def stream(self, path):
        events = []
        with urllib.request.urlopen(self.base + path, timeout=600) as r:
            for raw in r:
                line = raw.decode().strip()
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
        return events


@unittest.skipIf(REX is None, "Rex checkout not found (set REX_APP_TEST_REX)")
class RexAppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="rex-app-test-"))
        cls.data = cls.tmp / "my_files"
        cls.data.mkdir()
        text = "".join(f"The quick brown fox jumps over the lazy dog {i % 10}. Rex trains on local files.\n" for i in range(300))
        (cls.data / "notes.txt").write_text(text, encoding="utf-8")
        (cls.data / "more.md").write_text("# Notes\nRex App is a local app for Rex.\n" * 40, encoding="utf-8")
        cls.rex_before = tree_hash(REX)
        cls.port = free_port()
        cls.home = cls.tmp / "home"
        env = dict(os.environ, REX_APP_HOME=str(cls.home))
        env.pop("REX_DIR", None)
        cls.server = subprocess.Popen([sys.executable, str(REPO / "rex_app.py"), "--rex", str(REX),
                                       "--port", str(cls.port), "--no-browser", "--home", str(cls.home)],
                                      env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        cls.c = Client(f"http://127.0.0.1:{cls.port}")
        for _ in range(100):
            try:
                cls.c.get("/api/setup")
                break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("server did not start")

    @classmethod
    def tearDownClass(cls):
        cls.server.terminate()
        try:
            cls.server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            cls.server.kill()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def wait_train(self, timeout=900):
        t0 = time.time()
        while time.time() - t0 < timeout:
            s = self.c.get("/api/train/status")
            if s["state"] not in ("running", "stopping"):
                return s
            time.sleep(0.5)
        self.fail("training did not finish in time")

    def test_01_setup_and_ui(self):
        s = self.c.get("/api/setup")
        self.assertTrue(s["rex_ok"])
        self.assertEqual(Path(s["rex_dir"]), REX)
        with urllib.request.urlopen(self.c.base + "/", timeout=30) as r:
            html = r.read().decode()
        self.assertIn("Train on my files", html)
        self.assertIn("flips bits in the 8T shards on disk", html)

    def test_02_info_only_reads(self):
        info = self.c.get("/api/info")
        p = {k: v["parsed"] for k, v in info["presets"].items()}
        self.assertEqual(p["8t"]["params_total"], 8_053_295_666_944)
        self.assertEqual(p["8t"]["params_1bit"], 8_053_063_680_000)
        self.assertEqual(p["8t"]["params_dense"], 231_986_944)
        self.assertEqual(p["8t"]["active_per_token"], 1_842_119_776)
        self.assertEqual(p["small"]["params_total"], 12_920_128)
        self.assertEqual(p["medium"]["params_total"], 307_010_688)
        # Cross-check against Rex's own CLI output for the small preset.
        r = subprocess.run([sys.executable, str(REX / "model.py"), "--info", "--preset", "small", "--device", "cpu",
                            "--dir", str(self.tmp / "cli-small")], capture_output=True, text=True, cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"GRAND TOTAL PARAMS:    {p['small']['params_total']:,}", r.stdout)
        h = info["shards_8t"]
        self.assertEqual(h["expected"], 160)
        self.assertEqual(h["shard_bytes"], 6_291_456_000)
        # Model info must not leave shards it created for small/medium.
        self.assertFalse((self.home / "scratch-info").exists())
        self.assertEqual(info["preset_shards"]["small"]["present"], 0)

    def test_03_shard_health_counts_sizes(self):
        from rex_app.server import shard_health
        fake = self.tmp / "fake8t"
        (fake / "shards").mkdir(parents=True)
        for s in range(3):
            with open(fake / "shards" / f"layer_00_shard_{s:02d}.bin", "wb") as f:
                f.truncate(1000)  # sparse file of the right size
        with open(fake / "shards" / "layer_00_shard_03.bin", "wb") as f:
            f.truncate(999)
        h = shard_health(fake, 16, 10, 1000)
        self.assertEqual((h["present"], h["right_size"], h["wrong_size"], h["missing"]), (4, 3, 1, 156))

    def test_04_train_small_and_checkpoint(self):
        code, s = self.c.post("/api/train/start", {"folder": str(self.data), "preset": "small", "checkpoint": "t1",
                                                   "steps": 6, "batch_size": 4, "device": "cpu", "save_every": 3})
        self.assertEqual(code, 200, s)
        s = self.wait_train()
        self.assertEqual(s["state"], "finished", "\n".join(s["log"]))
        self.assertEqual(len(s["points"]), 6)
        self.assertLess(s["points"][-1]["train_loss"], s["points"][0]["train_loss"])
        ck = self.home / "checkpoints" / "t1"
        for f in ("dense_weights.npz", "meta.json", "optimizer.npz"):
            self.assertTrue((ck / f).is_file(), f)
        meta = json.loads((ck / "meta.json").read_text())
        self.assertEqual(meta["preset"], "small")
        self.assertEqual(meta["step"], 6)
        lst = self.c.get("/api/checkpoints")["checkpoints"]
        self.assertIn("t1", [c["name"] for c in lst])

    def test_05_generate_streams_from_checkpoint(self):
        ev = self.c.stream("/api/generate?prompt=The%20quick&checkpoint=t1&max_tokens=40&temperature=0.7&seed=3&device=cpu")
        self.assertEqual(ev[0]["type"], "start", ev[:2])
        self.assertEqual(ev[0]["preset"], "small")
        self.assertEqual(ev[0]["step"], 6)
        toks = [e for e in ev if e["type"] == "token"]
        self.assertGreaterEqual(len(toks), 40)
        self.assertEqual(ev[-1]["type"], "done")
        self.assertTrue(ev[-1]["output"].startswith("The quick"))
        # Same seed gives the same bytes again (deterministic sampling path).
        ev2 = self.c.stream("/api/generate?prompt=The%20quick&checkpoint=t1&max_tokens=40&temperature=0.7&seed=3&device=cpu")
        self.assertEqual(ev[-1]["output"], ev2[-1]["output"])

    def test_06_stop_and_resume(self):
        code, s = self.c.post("/api/train/start", {"folder": str(self.data), "preset": "small", "checkpoint": "t2",
                                                   "steps": 400, "device": "cpu", "save_every": 2})
        self.assertEqual(code, 200, s)
        t0 = time.time()
        while time.time() - t0 < 300:
            if len(self.c.get("/api/train/status")["points"]) >= 3:
                break
            time.sleep(0.3)
        code, s = self.c.post("/api/train/stop", {})
        self.assertEqual(code, 200)
        s = self.wait_train(60)
        self.assertEqual(s["state"], "stopped")
        stopped_at = s["last_saved_step"]
        self.assertIsNotNone(stopped_at)
        self.assertGreaterEqual(stopped_at, 2)
        self.assertLess(stopped_at, 400)
        code, s = self.c.post("/api/train/start", {"folder": str(self.data), "preset": "small", "checkpoint": "t2",
                                                   "steps": 3, "device": "cpu", "mode": "resume"})
        self.assertEqual(code, 200, s)
        s = self.wait_train()
        self.assertEqual(s["state"], "finished", "\n".join(s["log"]))
        self.assertTrue(any(l.strip().startswith("Resume:") for l in s["log"]), "\n".join(s["log"]))
        self.assertEqual(s["points"][0]["step"], stopped_at + 1)
        self.assertEqual(s["last_saved_step"], stopped_at + 3)

    def test_07_checkpoint_management(self):
        code, r = self.c.post("/api/checkpoints/rename", {"name": "t1", "new_name": "t1-renamed"})
        self.assertEqual(code, 200, r)
        names = [c["name"] for c in self.c.get("/api/checkpoints")["checkpoints"]]
        self.assertIn("t1-renamed", names)
        code, r = self.c.post("/api/checkpoints/delete", {"name": "t1-renamed"})
        self.assertEqual(code, 200, r)
        names = [c["name"] for c in self.c.get("/api/checkpoints")["checkpoints"]]
        self.assertNotIn("t1-renamed", names)
        code, r = self.c.post("/api/checkpoints/delete", {"name": "../escape"})
        self.assertEqual(code, 400)

    def test_08_8t_training_needs_confirmation(self):
        code, r = self.c.post("/api/train/start", {"folder": str(self.data), "preset": "8t", "checkpoint": "big",
                                                   "steps": 1, "device": "cpu"})
        self.assertEqual(code, 409, r)
        self.assertIn("flips", r["error"])
        self.assertFalse((self.home / "checkpoints" / "big").exists())

    def test_09_rex_checkout_unchanged(self):
        self.assertEqual(tree_hash(REX), self.rex_before)


if __name__ == "__main__":
    unittest.main()
