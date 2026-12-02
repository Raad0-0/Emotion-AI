# Emotion-AI

Unified emotion detection from text and audio, with a Gradio web app (`main.py`).

- **Text:** emotion classification on the Kaggle emotion dataset.
- **Audio:** emotion classification on RAVDESS emotional speech audio, using MFCC features (librosa, 13 MFCCs, 16 kHz).

The app has two tabs — Text (type something, get the predicted emotion) and Audio (upload an audio file, get the predicted emotion).

## Structure

```
.
├── main.py                 # Gradio app: Text + Audio tabs
├── scripts/
│   ├── main_logic.py       # detect_text_emotion / detect_audio_emotion; loads the models
│   ├── train_model.py      # Train the text model
│   ├── train_audio_model.py
│   ├── preprocess_text.py
│   ├── preprocess_audio.py
│   ├── predict_audio.py
│   ├── explore_text_data.py
│   └── genrate_label.py
├── models/
│   ├── audio_emotion_model.pkl
│   ├── text_emotion_model.pkl
│   └── text_vectorizer.pkl
├── notebook/
├── requirement.txt         # NOTE: singular filename, see below
└── README.md
```

## Data

`data/` is not committed. To train the models yourself, create a `data/` folder and download:

- Text: https://www.kaggle.com/datasets/parulpandey/emotion-dataset
- Audio: https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio

The trained models are already committed in `models/`, so the Gradio app can run without training.

## Setup

```bash
pip install -r requirement.txt
python main.py
```

### Known issues — read before running

1. **The dependency file is incomplete.** `requirement.txt` (singular — that is the actual filename) lists only `nltk==3.8.1`, `librosa==0.10.0`, and `numpy==1.24.0`. It does not include `gradio` (used by `main.py`) or `joblib` / `scikit-learn` (used by `scripts/main_logic.py` to load the `.pkl` models). Install those as well, e.g. `pip install gradio scikit-learn joblib`.
2. **Absolute model paths.** `scripts/main_logic.py` loads the models from hardcoded Windows paths under `C:/Users/raada/Documents/Pray&Hope/models/` (and `main.py` has a commented-out absolute path to a test `.wav` file). Update those three `joblib.load(...)` paths to the relative `models/` folder in this repo before running, e.g. `models/audio_emotion_model.pkl`.

## Repository

https://github.com/Raad0-0/Emotion-AI
