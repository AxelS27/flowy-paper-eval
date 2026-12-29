# Flowy Paper Evaluation Artifact

Reproducibility package for the applied study evaluating local streaming ASR (`spacewave/sherpa-onnx-streaming-zipformer2-id`, INT8) versus cloud streaming ASR (Deepgram Nova-3) with allowlist-constrained LLM intent routing on Windows desktop automation.

## Attribution

This evaluation builds upon **Flowy v1.0.5** ([AxelS27/flowy](https://github.com/AxelS27/flowy)). Credit is due to all upstream Flowy repository contributors for the base desktop application. This separate repository isolates the frozen `v1.0.5` code snapshot, audio test clips, and empirical evaluation outputs used in the paper.

## Included Evaluation Artifacts

- `results-zipformer.csv`, `results-deepgram-off.csv`, `results-deepgram-on.csv`: 72 streaming ASR session logs (24 WAV clips × 3 configurations; Deepgram Nova-3 uses `language=id`, and `results-zipformer.csv` logs the default CLI flag `keyterms=on` even though `SherpaOnnxStreamingProvider` ignores keyterms) recorded on AMD Ryzen 9 8945H (16 GB RAM, Windows 11 Home, Node.js v22.23.2).
- `results-whisper-small.csv`, `results-whisper-base.csv`, `eval/results-whisper-small.json`, `eval/results-whisper-base.json`: buffered (non-streaming) local multilingual INT8 CPU baselines (`faster-whisper` via CTranslate2) evaluated on the same 24 WAV clips.
- `data/clean/*.wav` & `data/noise/*.wav`: 12 base voice commands recorded on a smartphone built-in microphone (mono 16 kHz 16-bit PCM; quiet 61.78 s total, stationary fan/AC noise 61.44 s total).
- `eval/eval_whisper_baseline.py`: reproducible script for the buffered `faster-whisper` (`base` and `small`, INT8) local baselines.
- `eval/eval_router_72.cjs`: reproducible script evaluating all 72 ASR transcripts against Flowy's four default active routines (`Deep Focus`, `Gaming Zone`, `Stealth Meeting`, `Night Chill`) in online (configured with the legacy `gemini-2.5-flash` ID, which Google's Gemini API automatically redirects to `gemini-3.5-flash-lite` as of Dec. 1, 2026, verified via `response.modelVersion`; caching unique transcripts) and built-in offline (`Stage 1 + Stage 4`) modes.
- `eval/eval_trigger_baseline.py`: deterministic word-boundary trigger-phrase offline baseline across all 16 default routine triggers (streaming and buffered transcripts).
- `eval/router-eval-72.json`: recorded 72-run routing outcomes and unique-call latencies.
- `eval/metrics-ledger.json`: aggregated ASR summary metrics.

## Privacy Note

The raw user-survey CSV containing participant names is intentionally excluded from this repository. Only anonymized aggregate findings (`U1–U7`) are reported in the paper.

## Reproducing the Benchmarks

```bash
npm install
npm run download:stt-model
npm run build:electron
# Streaming ASR benchmarks
node scripts/eval-stt.cjs
# Buffered local multilingual Whisper baselines (requires faster-whisper)
python eval/eval_whisper_baseline.py --model small --compute-type int8 --language id
python eval/eval_whisper_baseline.py --model base --compute-type int8 --language id
# 72-transcript intent router benchmark (requires FLOWY_GEMINI_API_KEY)
node eval/eval_router_72.cjs
# Deterministic trigger-phrase offline baseline
python eval/eval_trigger_baseline.py
```
