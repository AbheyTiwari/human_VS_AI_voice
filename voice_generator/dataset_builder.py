import os
import io
import uuid
import numpy as np
import soundfile as sf
import librosa
from datasets import load_dataset, Audio

# ---------------- CONFIG ----------------
SAMPLE_RATE = 16000
CLIP_DURATION = 3  # seconds
SAMPLES_PER_CLIP = SAMPLE_RATE * CLIP_DURATION

# ----------------------------------------

def normalize_audio(y):
    if np.max(np.abs(y)) > 0:
        y = y / np.max(np.abs(y))
    return y


def chunk_audio(y):
    if len(y) < SAMPLES_PER_CLIP:
        y = np.pad(y, (0, SAMPLES_PER_CLIP - len(y)))
        return [y]

    chunks = []
    for i in range(0, len(y) - SAMPLES_PER_CLIP + 1, SAMPLES_PER_CLIP):
        chunks.append(y[i:i + SAMPLES_PER_CLIP])
    return chunks


def save_wav(y, path):
    sf.write(path, y, SAMPLE_RATE)


def load_stream(dataset_name, subset=None):
    if subset:
        ds = load_dataset(dataset_name, subset, streaming=True)
    else:
        ds = load_dataset(dataset_name, streaming=True)

    ds = ds.cast_column("audio", Audio(decode=False))
    return ds


def process_stream(ds, out_dir, label_name, max_files):
    os.makedirs(out_dir, exist_ok=True)
    saved = 0

    for sample in ds:
        if saved >= max_files:
            break

        try:
            audio_entry = sample.get("audio")
            if not audio_entry:
                continue

            audio_bytes = audio_entry.get("bytes")
            if not audio_bytes:
                continue

            y, sr = sf.read(io.BytesIO(audio_bytes))
            y = librosa.to_mono(y)
            y = np.squeeze(y)

            if sr != SAMPLE_RATE:
                y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)

            y = normalize_audio(y)
            chunks = chunk_audio(y)

            for chunk in chunks:
                if saved >= max_files:
                    break

                fname = f"{label_name}_{uuid.uuid4().hex[:8]}.wav"
                path = os.path.join(out_dir, fname)
                save_wav(chunk, path)
                saved += 1

        except Exception:
            continue

    print(f"[✓] Saved {saved} samples to {out_dir}")


def main():
    print("=== DATASET BUILDER ===")

    human_out = input("Path to HUMAN data folder: ").strip()
    ai_out = input("Path to AI data folder: ").strip()

    n = int(input("Number of samples per class: ").strip())

    print("\nLoading datasets...\n")

    print("→ Human: People's Speech (clean_sa)")
    ds_human = load_stream("MLCommons/peoples_speech", "clean_sa")

    print("→ AI: UncovAI TTS")
    ds_ai = load_stream("UncovAI/UncovAI_TTS")

    print("\nProcessing HUMAN samples...")
    process_stream(ds_human, human_out, "human", n)

    print("\nProcessing AI samples...")
    process_stream(ds_ai, ai_out, "ai", n)

    print("\nDone.")


if __name__ == "__main__":
    main()
