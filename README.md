# Rex App

**Rex App** is a local, fully offline app for **Rex** ([fitzyracing1/rex](https://github.com/fitzyracing1/rex)), the 8.053-trillion-parameter 1-bit memory-mapped Sparse MoE Transformer built by fitzyracing1. It gives Rex a browser UI on your own computer for chatting/generating, training on your own files, checking model info and shard health, and managing checkpoints.

Rex App runs a small Python standard-library web server on `127.0.0.1` and serves a single-page UI. It drives Rex through its command line (`model.py --train-dir`, `model.py --info`) and, for streaming generation, by importing Rex's `model.py` read-only. It never modifies Rex. Nothing is uploaded, and there is no telemetry.

## Rex and its presets

Rex by fitzyracing1 is built and runs on a consumer desktop (about 1 TB SSD plus an NVIDIA RTX 5070) or on the CPU with NumPy. Rex App supports all three Rex presets:

| Preset | Parameters | Shard storage | Notes |
|---|---|---|---|
| `small` | 12,920,128 (12.9M) | 4 shards, 1.57 MB | Fast on CPU; shards are created automatically |
| `medium` | 307,010,688 (307M) | 8 shards, 37.7 MB | Shards are created automatically |
| `8t` (default) | 8,053,295,666,944 (8.053T) | 160 shards, 1.006633 TB | The full model; needs the shards in the 8T data dir, e.g. `C:\max-param-model-8T` |

**Rex's weights start random.** The 1-bit expert weights are pseudo-random bits and the dense weights are randomly initialized, so before training, generated text is random bytes. Rex App trains Rex on **your own files**, locally. The small and medium presets are byte-level models that learn the statistics of your files from scratch; they do not become a general chat assistant. Output reflects only what the model was trained on.

## Features

- **Chat**: prompt box, output streamed byte by byte as Rex generates it, preset and checkpoint picker, sampling settings (max new tokens, temperature, optional seed; Rex samples with temperature, default 0.8), and a CPU / CUDA / auto device choice. Stop button.
- **Train on my files**: choose a local folder (or a single file) with a folder browser, pick preset, checkpoint name, steps, learning rate, batch size, sequence length, save interval and device. Start, Stop and Resume, a live loss chart (step train loss, eval train loss, validation loss), the live Rex log, and a checkpoint table with Resume, Chat, Rename and Delete. "Chat" on a checkpoint opens the Chat tab with that checkpoint selected.
- **Model info**: the parameter counts printed by `model.py --info` for small, medium and 8t (total, 1-bit MoE, FP32 dense, active per token), plus 8T shard health: how many of the 160 shards are present at the right size (6,291,456,000 bytes each). Shard health only reads file sizes.
- **Setup**: path to a Rex checkout (the folder with `model.py`) and the 8T data dir. On Windows, `C:\max-param-model-8T` is auto-detected when it exists, the same way Rex does it.

### 8t training warning

Training the full 8t model flips 1-bit weights directly in the 8T shard files on disk. Rex App never opens the 8T shards for writing itself; only a training run you start does, through Rex. Before an 8t training run can start, Rex App shows a warning and requires you to tick *"I understand 8t training flips bits in the 8T shards on disk."* The server also refuses an unconfirmed 8t run. Generation opens shards read-only, and Model info only reads file sizes.

Stopping a run ends the Rex process. Rex saves the checkpoint every `--save-every` steps (Rex App defaults to 10) and at the end of a run, so after Stop the checkpoint holds the last periodic save. Resume continues from that saved step.

## Install

Python 3.10+ and NumPy (which Rex needs anyway):

```bash
git clone https://github.com/fitzyracing1/rex-app.git
cd rex-app
pip install numpy
```

You also need a Rex checkout ([fitzyracing1/rex](https://github.com/fitzyracing1/rex)). For the CUDA option, install the CUDA build of PyTorch that Rex uses (for the RTX 50-series, the cu128 build). Without it, Rex App uses the CPU.

## Run on Windows (desktop with the full 8T model)

The 8T shards stay in `C:\max-param-model-8T`. Point `--rex` at a current Rex checkout (one with `--preset` and `--train-dir`, commit e646ba2 or later) and `--data-dir` at the shards:

```powershell
git clone https://github.com/fitzyracing1/rex.git C:\rex-src
git clone https://github.com/fitzyracing1/rex-app.git C:\rex-app
cd C:\rex-app
python rex_app.py --rex C:\rex-src --data-dir C:\max-param-model-8T
```

An older `model.py` copied next to the shards (one without `--preset`) can't run the presets or training, so Rex App skips it when it looks for a Rex checkout and the Setup page asks for a current one instead. The 8T shards themselves work with any Rex version.

Tested on a Windows 11 desktop with an RTX 5070 and the full 8T model: all 160 shards were found at the right size, `--info` matched for all three presets, and the 8T model generated on CUDA at about 2.1 s per token.

The app opens `http://127.0.0.1:7860/` in your browser. Use `--no-browser` to skip that and `--port` to change the port.

## Run on Linux or macOS (small / medium)

```bash
git clone https://github.com/fitzyracing1/rex.git
cd rex-app
python3 rex_app.py --rex ../rex
```

Then open `http://127.0.0.1:7860/`. Train the small or medium preset on a folder of your files; their shards are created automatically in Rex App's data folder (`rex-app-data/presets/`). The full 8t preset works on these systems too if the 160 shards are present in the data dir.

Rex App keeps its settings, checkpoints and small/medium shards in `rex-app-data/` inside the rex-app folder (or `--home PATH`, or the `REX_APP_HOME` environment variable).

## Screenshots

Taken on Linux with the small preset trained on a small sample folder, CPU.

Chat, generating from a checkpoint trained for 70 steps:

![Chat](docs/screenshot-chat.png)

Train on my files, with the live loss chart, log and checkpoints:

![Train](docs/screenshot-train.png)

The warning shown before an 8t training run:

![8t warning](docs/screenshot-train-8t-warning.png)

Model info:

![Model info](docs/screenshot-info.png)

Setup:

![Setup](docs/screenshot-setup.png)

## Tests

```bash
REX_APP_TEST_REX=/path/to/rex python3 -m unittest discover -s tests -v
```

The tests start Rex App against a real Rex checkout and, with the small preset, train a few steps on a tiny folder, check the saved checkpoint, stream a generation from it, stop and resume a run, rename and delete checkpoints, parse `model.py --info` for all three presets, check shard-health counting, confirm an unconfirmed 8t run is refused, and confirm the Rex checkout is unchanged.

To regenerate the screenshots, run the app, then `node tools/screenshots.mjs http://127.0.0.1:7860 docs` (Node 22+ and Chrome/Chromium).

## Files

- `rex_app.py`: launcher
- `rex_app/server.py`: local HTTP server and API
- `rex_app/worker.py`: streaming generation worker that imports Rex read-only
- `rex_app/static/`: the single-page UI (`index.html`, `app.js`, `style.css`)
- `tests/test_rex_app.py`: automated tests
- `tools/screenshots.mjs`: screenshot helper
- `docs/`: screenshots

## License

MIT (c) 2026 Joshua Almeida
