# Olvis

Hands-free English + Telugu voice assistant for Windows. The full explanation and results are in the public showcase README.

| Folder | What it holds |
|---|---|
| `olvis/olvis.py` | Main loop: microphone, wake word, routing, brain, speech |
| `olvis/lang.py` | Language detection, Telugu speech-to-text, voices, reply style, instant replies |
| `olvis/actions.py` | Things Olvis can do: apps, web, weather, timers, volume, lock, power |
| `olvis/overlay.py` | On-screen orb |
| `wakeword/` | Wake-word model: `generate.py` (synthetic voices), `record_train.py` (own voice), `pipeline.py` (features, training, evaluation), `eval2.py` (clean re-test), results and the v1 weights (synthetic voices only) |
| `test/` | Small scripts used while building |

## Setup

These steps were written from the working laptop and have not been tried on a clean machine yet.

1. Install Python 3.12 and [Ollama](https://ollama.com), then run `ollama pull gemma3:4b`.
2. Create the environment: `py -3.12 -m venv .venv`, then `.venv\Scripts\pip install -r requirements.txt`.
3. Convert the Telugu speech model:
   `.venv\Scripts\ct2-transformers-converter --model vasista22/whisper-telugu-small --output_dir models/whisper-telugu-small-ct2 --quantization int8`,
   then copy the tokenizer and preprocessor files from the model's page into that folder.
4. Copy `olvis/settings.example.json` to `olvis/settings.json` and set your city.
5. First run needs `HF_HUB_OFFLINE=0` so the Whisper models can download. After that Olvis loads them offline.
6. Start with `.venv\Scripts\pythonw olvis\olvis.py`. For start at login, put a shortcut to that command in the Startup folder.

## Kept out of git

Voice recordings, wake clips, logs, the home city, and models (see `.gitignore`).
The final wake-word weights (`hey_olvis.pt`) are left out because they were trained partly on the owner's voice. Run `record_train.py` and `pipeline.py` to train your own.

## License

© 2026 Priyanka Pedduri. All rights reserved.
You are welcome to read this code. Please don't copy, reuse or redistribute it without written permission.
