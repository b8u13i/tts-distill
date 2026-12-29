import argparse
import json
from pathlib import Path
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate teacher TTS samples.")
    parser.add_argument("--sentences", type=Path, default=Path("data/sentences.txt"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/teacher_wavs"))
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--language", type=str, default="English")
    parser.add_argument("--ref-audio", type=str, required=True)
    parser.add_argument("--ref-text", type=str, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 means all lines")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir.parent / "metadata.jsonl"

    lines = [
        line.strip()
        for line in args.sentences.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit > 0:
        lines = lines[: args.limit]

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = Qwen3TTSModel.from_pretrained(
        args.model_id,
        device_map="cuda:0" if torch.cuda.is_available() else "cpu",
        dtype=dtype,
    )

    with manifest_path.open("w", encoding="utf-8") as mf:
        for idx, text in enumerate(lines):
            wavs, sr = model.generate_voice_clone(
                text=text,
                language=args.language,
                ref_audio=args.ref_audio,
                ref_text=args.ref_text,
            )
            wav_path = args.out_dir / f"sample_{idx:05d}.wav"
            sf.write(wav_path, wavs[0], sr)
            record = {
                "id": f"sample_{idx:05d}",
                "audio_path": str(wav_path),
                "sample_rate": sr,
                "text": text,
                "language": args.language,
            }
            mf.write(json.dumps(record) + "\n")

    print(f"Wrote {len(lines)} samples and manifest to {manifest_path}")


if __name__ == "__main__":
    main()
