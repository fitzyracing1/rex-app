#!/usr/bin/env python3
"""Streaming generation worker for Rex App.

Runs Rex's own model code (imported read-only from the Rex checkout, never modified) and
prints one JSON object per line so the app can stream tokens as they are produced.
Rex's CLI prints the whole completion at once and has no temperature flag, so the app
drives Rex's generate loop itself: same context handling, same temperature sampling,
same RNG seeding as Rex's Model8T.generate().

Shards are opened read-only here (writable_shards=False), so generating never changes them.
"""
import argparse
import codecs
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


_PROTO = sys.stdout  # protocol stream; Rex's own prints are sent to stderr


def emit(obj):
    _PROTO.write(json.dumps(obj, ensure_ascii=True) + "\n")
    _PROTO.flush()


def load_rex(rex_dir: Path):
    mp = rex_dir / "model.py"
    if not mp.is_file():
        raise SystemExit(f"ERROR: no model.py in Rex checkout {rex_dir}")
    spec = importlib.util.spec_from_file_location("rex_model", mp)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(rex_dir))
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rex", required=True)
    ap.add_argument("--preset", default=None, choices=["small", "medium", "8t"])
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--data-dir", default=None, help="8T data dir (holds shards/ and dense_weights.npz)")
    ap.add_argument("--preset-dir", default=None, help="shard dir for small/medium")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    a = ap.parse_args()
    sys.stdout = sys.stderr

    rex = load_rex(Path(a.rex))
    preset = a.preset
    ckpt = Path(a.checkpoint) if a.checkpoint else None
    meta = rex.checkpoint_meta(ckpt) if ckpt else None
    if ckpt and not (ckpt / "dense_weights.npz").is_file():
        emit({"type": "error", "message": f"no dense_weights.npz in checkpoint {ckpt}"})
        return 2
    if meta and meta.get("preset"):
        if preset and preset != meta["preset"]:
            emit({"type": "error", "message": f"checkpoint {ckpt} was trained with preset {meta['preset']} but {preset} was requested"})
            return 2
        preset = meta["preset"]
    preset = preset or "8t"
    rex.set_preset(preset)

    # Same data-dir resolution as Rex's main(), plus the app's configured 8T data dir.
    if ckpt and meta and meta.get("shards_dir") and preset != "8t":
        rex.set_base_dir(Path(meta["shards_dir"]).parent)
    elif ckpt and meta and meta.get("shards_dir") and preset == "8t" and not a.data_dir:
        rex.set_base_dir(Path(meta["shards_dir"]).parent)
    elif preset != "8t":
        rex.set_base_dir(Path(a.preset_dir) if a.preset_dir else Path.cwd() / f"rex-{preset}")
    elif a.data_dir:
        rex.set_base_dir(a.data_dir)

    if preset == "8t":
        missing = [rex.shard_path(l, s) for l in range(rex.N_LAYERS) for s in range(rex.SHARDS_PER_LAYER)
                   if not (rex.shard_path(l, s).exists() and rex.shard_path(l, s).stat().st_size == rex.SHARD_BYTES)]
        if missing:
            emit({"type": "error", "message": f"{len(missing)} of {rex.TOTAL_SHARDS} 8T shards missing or wrong size in {rex.SHARDS_DIR}"})
            return 2
    else:
        rex.ensure_preset_shards()  # small/medium only: creates their own small shards if missing

    cuda_ok = rex.torch is not None and rex.torch.cuda.is_available()
    if a.device == "cuda" and not cuda_ok:
        emit({"type": "error", "message": "CUDA requested but CUDA is not available (PyTorch with CUDA not found)"})
        return 2
    use_cuda = cuda_ok and a.device in ("auto", "cuda")
    rex.USE_CUDA = use_cuda

    t_load = time.perf_counter()
    model = rex.Model8T(writable_shards=False, use_cuda=use_cuda)
    try:
        if ckpt:
            meta = rex.load_checkpoint_dense(model, ckpt)
        if a.seed is not None:
            model.rng = np.random.default_rng(a.seed)
        emit({"type": "start", "preset": preset, "device": rex.device_str(),
              "checkpoint": str(ckpt) if ckpt else None, "step": (meta or {}).get("step"),
              "shards_dir": str(rex.SHARDS_DIR), "load_s": round(time.perf_counter() - t_load, 3)})

        max_new = max(0, a.max_tokens)
        ids = list(a.prompt.encode("utf-8"))[:max(0, rex.MAX_SEQ_LEN - max_new)]
        prompt_len = len(ids)
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        lat = []
        produced = bytearray()
        for i in range(max_new):
            t0 = time.perf_counter()
            logits = model.forward(np.array(ids, dtype=np.int32))
            if model.use_cuda:
                logits = logits.cpu().numpy()
                rex.torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            lat.append(dt)
            last = logits[-1] / max(a.temperature, 1e-4)
            probs = rex.softmax(last)
            nxt = int(model.rng.choice(rex.VOCAB_SIZE, p=probs))
            ids.append(nxt)
            produced.append(nxt)
            text = dec.decode(bytes([nxt]))
            emit({"type": "token", "i": i + 1, "byte": nxt, "text": text, "dt": round(dt, 4)})
        tail = dec.decode(b"", final=True)
        if tail:
            emit({"type": "token", "i": max_new, "byte": None, "text": tail, "dt": 0})
        full = bytes(ids).decode("utf-8", errors="replace")
        emit({"type": "done", "tokens": len(produced), "prompt_tokens": prompt_len,
              "mean_s_per_token": round(float(np.mean(lat)), 4) if lat else None,
              "output": full, "completion": bytes(produced).decode("utf-8", errors="replace")})
    finally:
        model.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
