#!/usr/bin/env python3
"""Buffered (non-streaming) multilingual local baseline using faster-whisper INT8 on CPU.

Evaluates the exact 24 WAV clips in flowy/data/{clean,noise}/clip01..12.wav using
the exact same Unicode letter/digit normalization and word-level Levenshtein S/D/I
algorithm as flowy/scripts/eval-stt.cjs (electron/backend/stt/wer.ts).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import time
import unicodedata
import wave
from pathlib import Path
from typing import Dict, List, Tuple

PURE_ID_CLIPS = {"clip01", "clip02", "clip03", "clip08", "clip11"}


def normalize_for_wer(text: str) -> List[str]:
    low = text.lower()
    cleaned = []
    for ch in low:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N") or ch.isspace():
            cleaned.append(ch)
        else:
            cleaned.append(" ")
    return re.sub(r"\s+", " ", "".join(cleaned)).strip().split()


def compute_wer(ref_text: str, hyp_text: str) -> Dict:
    ref = normalize_for_wer(ref_text)
    hyp = normalize_for_wer(hyp_text)
    n, m = len(ref), len(hyp)
    # dp[i][j] = (cost, S, D, I)
    dp: List[List[Tuple[int, int, int, int]]] = [[(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                sub = dp[i - 1][j - 1]
                dele = dp[i - 1][j]
                ins = dp[i][j - 1]
                cand = [
                    (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                    (dele[0] + 1, dele[1], dele[2] + 1, dele[3]),
                    (ins[0] + 1, ins[1], ins[2], ins[3] + 1),
                ]
                dp[i][j] = min(cand, key=lambda x: x[0])
    cost, s, d, ins = dp[n][m]
    return {
        "wer": (cost / n) if n else 0.0,
        "substitutions": s,
        "deletions": d,
        "insertions": ins,
        "refWords": n,
    }


import numpy as np

def load_wav_float32(wav_path: Path) -> Tuple[np.ndarray, float]:
    with wave.open(str(wav_path), "rb") as w:
        assert w.getnchannels() == 1 and w.getframerate() == 16000 and w.getsampwidth() == 2, (
            f"Unexpected WAV format: {wav_path}"
        )
        raw = w.readframes(w.getnframes())
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return audio, w.getnframes() / float(w.getframerate())


def summarize(rows: List[Dict], label: str) -> Dict:
    ref_words = sum(r["refWords"] for r in rows)
    subs = sum(r["substitutions"] for r in rows)
    dels = sum(r["deletions"] for r in rows)
    ins = sum(r["insertions"] for r in rows)
    errs = subs + dels + ins
    exact = sum(1 for r in rows if r["wer"] == 0.0)
    walls = [r["wallSec"] * 1000.0 for r in rows]
    rtfs = [r["rtf"] for r in rows]
    return {
        "slice": label,
        "n": len(rows),
        "ref_words": ref_words,
        "S": subs,
        "D": dels,
        "I": ins,
        "errors": errs,
        "pooled_wer_pct": round(100.0 * errs / ref_words, 2) if ref_words else 0.0,
        "exact": exact,
        "exact_pct": round(100.0 * exact / len(rows), 1) if rows else 0.0,
        "median_wall_ms": round(statistics.median(walls), 0) if walls else 0.0,
        "min_wall_ms": round(min(walls), 0) if walls else 0.0,
        "max_wall_ms": round(max(walls), 0) if walls else 0.0,
        "mean_rtf": round(statistics.fmean(rtfs), 3) if rtfs else 0.0,
    }


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    default_data = repo_root / "data" if (repo_root / "data").is_dir() else repo_root.parent / "flowy" / "data"
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="small", help="Whisper model size: tiny, base, small, medium")
    parser.add_argument("--compute-type", default="int8", help="CTranslate2 compute type (int8)")
    parser.add_argument("--language", default="id", help="ISO language code or 'auto'")
    parser.add_argument("--data-dir", type=Path, default=default_data)
    parser.add_argument("--out-csv", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()
    if args.out_csv is None:
        args.out_csv = repo_root / f"results-whisper-{args.model}.csv"
    if args.out_json is None:
        args.out_json = Path(__file__).resolve().parent / f"results-whisper-{args.model}.json"

    from faster_whisper import WhisperModel

    t_load0 = time.perf_counter()
    model = WhisperModel(args.model, device="cpu", compute_type=args.compute_type, cpu_threads=8)
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    print(f"Loaded faster-whisper '{args.model}' ({args.compute_type}, CPU 8t) in {load_ms:.0f} ms")

    lang = None if args.language == "auto" else args.language
    rows: List[Dict] = []

    for cond in ("clean", "noise"):
        cdir = args.data_dir / cond
        for wav_path in sorted(cdir.glob("*.wav")):
            clip = wav_path.stem
            ref_path = cdir / f"{clip}.txt"
            if not ref_path.is_file():
                continue
            ref = ref_path.read_text(encoding="utf-8").strip()
            audio_np, dur = load_wav_float32(wav_path)

            t0 = time.perf_counter()
            segments, info = model.transcribe(
                audio_np,
                language=lang,
                beam_size=1,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            hyp = " ".join(seg.text.strip() for seg in segments).strip()
            wall_sec = time.perf_counter() - t0

            w = compute_wer(ref, hyp)
            row = {
                "provider": f"faster-whisper-{args.model}-{args.compute_type}",
                "condition": cond,
                "clip": clip,
                "stratum": "pure_id" if clip in PURE_ID_CLIPS else "code_switched_id_en",
                "language": info.language,
                "reference": ref,
                "hypothesis": hyp,
                "wer": round(w["wer"], 4),
                "substitutions": w["substitutions"],
                "deletions": w["deletions"],
                "insertions": w["insertions"],
                "refWords": w["refWords"],
                "audioSec": round(dur, 2),
                "wallSec": round(wall_sec, 3),
                "rtf": round(wall_sec / dur, 3) if dur > 0 else 0.0,
            }
            rows.append(row)
            print(f"  {cond:5s}/{clip} WER={100*w['wer']:5.1f}% ({w['substitutions']}/{w['deletions']}/{w['insertions']}) {wall_sec*1000:5.0f}ms | {hyp}")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    slices = {
        "all": summarize(rows, "all"),
        "clean": summarize([r for r in rows if r["condition"] == "clean"], "clean"),
        "noise": summarize([r for r in rows if r["condition"] == "noise"], "noise"),
        "pure_id_all": summarize([r for r in rows if r["stratum"] == "pure_id"], "pure_id_all"),
        "pure_id_clean": summarize([r for r in rows if r["stratum"] == "pure_id" and r["condition"] == "clean"], "pure_id_clean"),
        "pure_id_noise": summarize([r for r in rows if r["stratum"] == "pure_id" and r["condition"] == "noise"], "pure_id_noise"),
        "code_switched_all": summarize([r for r in rows if r["stratum"] == "code_switched_id_en"], "code_switched_all"),
        "code_switched_clean": summarize([r for r in rows if r["stratum"] == "code_switched_id_en" and r["condition"] == "clean"], "code_switched_clean"),
        "code_switched_noise": summarize([r for r in rows if r["stratum"] == "code_switched_id_en" and r["condition"] == "noise"], "code_switched_noise"),
    }
    summary = {
        "model": args.model,
        "compute_type": args.compute_type,
        "language_arg": args.language,
        "mode": "buffered_non_streaming_cpu",
        "load_ms": round(load_ms, 0),
        "slices": slices,
        "rows": rows,
    }
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SUMMARY ===")
    for k in ("all", "clean", "noise", "pure_id_all", "pure_id_clean", "pure_id_noise", "code_switched_all", "code_switched_clean", "code_switched_noise"):
        s = slices[k]
        print(
            f"  {k:20s}: {s['S']}/{s['D']}/{s['I']} WER={s['pooled_wer_pct']:5.2f}% ({s['errors']}/{s['ref_words']}) "
            f"exact={s['exact']}/{s['n']} ({s['exact_pct']:.1f}%) wall_med={s['median_wall_ms']:.0f}ms RTF={s['mean_rtf']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
