import argparse
import json
from pathlib import Path
import numpy as np
import soundfile as sf


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate generated TTS dataset.")
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    durations = []
    missing = 0
    empty = 0

    for row in rows:
        path = Path(row["audio_path"])
        if not path.exists():
            missing += 1
            continue
        audio, sr = sf.read(path)
        if audio.size == 0 or float(np.max(np.abs(audio))) < 1e-4:
            empty += 1
        durations.append(len(audio) / sr)

    mean_dur = float(np.mean(durations)) if durations else 0.0
    print(f"Total rows: {len(rows)} | Missing: {missing} | Silent/empty: {empty} | Mean sec: {mean_dur:.2f}")


if __name__ == "__main__":
    main()
