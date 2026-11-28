# CloakBreak

**Real-time speech-deepfake detection for compressed, noisy calls — trained and evaluated on Vast.ai GPUs.**

> CloakBreak fine-tunes a WavLM detector on modern cloned speech with codec, phone-band and noise augmentation. It scores 2.5 s speech windows, compares itself with a legacy replay-attack detector in the browser, and exposes the attention pattern behind each score. The measured headline result is **5.67% EER versus 58.17% for the legacy detector** when real LibriSpeech speech and unseen Kokoro clones are both passed through Opus 16 kbps.

- **Goal:** detector-only defense against cloned voices on real call channels
- **Key capabilities:** samples, file/link analysis, bounded-lag live mic, detector comparison, window timeline, attention view
- **Evidence:** [`results/`](results/), [real screenshots](docs/screenshots/), [quickstart](#try-it-in-5-minutes)

![CloakBreak demo analyzing a Kokoro clone: CloakBreak reports CLONE with score 1.000 while the legacy detector reports REAL with score 0.080](docs/screenshots/readme-hero.png)

*Real application screenshot cropped to the first screen, not a mockup. The full capture is [also committed](docs/screenshots/real-samples-kokoro-desktop.png), and the rendered values are saved in [`results/try_samples_real.json`](results/try_samples_real.json). The six demo clips are hand-picked test-split clips, not a benchmark.*

## Demo video

Demo video: [watch on YouTube](https://youtu.be/M4hjk5di0oM). The narration is a text-to-speech voice. Analysis waits are trimmed, except the Opus 16 kbps scene, which is one unbroken take.

| At a glance | Answer |
| :--- | :--- |
| What it detects | Synthetic or cloned speech in 2.5 s windows |
| What it does not do | Clone voices publicly or make forensic determinations |
| Model | WavLM-Base-Plus fine-tune, exported as fp32 ONNX |
| Operating threshold | 0.9526, selected on validation data only |
| Demo | FastAPI + React/TypeScript, with samples, upload/link analysis, and experimental live mic |
| Verification | 106 CPU tests, measured latency, real application screenshots, raw result files in `results/` |

## Why This Matters

- The FBI warned in May 2025 that attackers were sending **AI-generated voice messages impersonating senior US officials** to gain account access ([FBI IC3 PSA I-051525-PSA](https://www.ic3.gov/PSA/2025/PSA250515/)).
- The FCC ruled in February 2024 that **AI-generated voices count as artificial voices under the TCPA** ([FCC-24-17](https://www.fcc.gov/document/fcc-confirms-tcpa-applies-ai-technologies-generate-human-voices)).

Real calls are compressed, band-limited and noisy. A useful detector therefore has to work after Opus and phone-channel degradation, not only on clean studio WAV files.

## How It Works

```text
TRAINING DATA (Vast RTX 4090)             TRAINING + EVALUATION (Vast RTX 3090)
InTheWild real/spoof ──┐                  dataset restore + overlap checks
LibriSpeech real ──────┼─► normalize ──►  trivial-feature shortcut gate
Chatterbox clones ─────┘    2.5-10 s      (must stay below AUROC 0.60)
Kokoro clips: held out                       │
for testing only                             ▼
                                  WavLM-Base-Plus + attentive pooling
                                  augmentation: Opus, phone, noise, EQ, clipping
                                             │
                                             ▼
                                  fp32 ONNX export + 13-slice evaluation

LIVE DEMO (CPU)
live mic ──► newest rolling 2.5 s window ──┐
sample / upload / link ──► non-overlapping ─┼─► speech-gated windows
                                             │
                                             ▼
                                  fp32 ONNX detector ──► raw score + attention
                                             │
                                             ▼
                    CLONE when 2 of any 3 consecutive speech windows reach 0.9526
```

## Architecture & Capability Mapping

| Component | Where | What it powers |
| :--- | :--- | :--- |
| Dataset pipeline | `src/generate_spoofs.py`, `scripts/session1_vast.sh` | InTheWild, LibriSpeech, Chatterbox training clones, held-out Kokoro test clips |
| Training pipeline | `src/train.py`, `scripts/session2_vast.sh` | Shortcut gate, two-stage fine-tune, checkpoints, ONNX export, evaluation |
| Detector | `src/model.py` | WavLM backbone, attentive statistics pooling, torch/ONNX runtimes, legacy baseline wrapper |
| Analysis engine | `src/analysis.py`, `src/jobs.py` | Speech-gated windows, 2-of-3 verdict, FIFO jobs, upload/link decoding |
| Live scorer | `src/live.py` | Newest-window inference, stale-window dropping, bounded lag, smoothed live verdict |
| Web application | `app/main.py`, `web/src/` | One URL for API and UI, detector face-off, waveform timeline, attention view, honest-limit chips |
| Verification | `tests/`, `scripts/bench_*.py`, `scripts/render_screenshots.py` | CPU tests, latency/lag measurements, browser-path checks, real screenshots |

## Try It in 5 Minutes

### 1. Install and build

```bash
git clone https://github.com/cipoklean/cloakbreak.git
cd cloakbreak
python3.11 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements-cpu.txt
cd web && npm ci && npm run build && cd ..
```

Use Node 20 or newer for the frontend build. Install `ffmpeg` for upload and link decoding. On Debian/Ubuntu: `sudo apt install ffmpeg`.

### 2. Run the test suite

```bash
.venv/bin/python -m pytest -q
```

### 3. Run the interface

```bash
CLOAKBREAK_BACKEND=mock .venv/bin/uvicorn app.main:app --port 8000
```

Open `http://localhost:8000`. The mock backend exercises the interface without downloading model weights; it is not evidence of detection accuracy.

### 4. Run the trained detector

The fp32 ONNX weights and sample audio live in private Hugging Face repositories because the dataset contains generated speech. With access:

```bash
.venv/bin/hf download Cipoklean/cloakbreak-wavlm onnx/cloakbreak_fp32.onnx --local-dir artifacts/session2
CLOAKBREAK_BACKEND=onnx \
CLOAKBREAK_MODEL_PATH=artifacts/session2/onnx/cloakbreak_fp32.onnx \
CLOAKBREAK_BASELINE_ID=Vansh180/deepfake-audio-wav2vec2 \
.venv/bin/uvicorn app.main:app --port 8000
```

The threshold in `results/threshold_calibration.json` is loaded only when its model SHA matches the ONNX file.

### What the demo shows

The six allowlisted Try samples clips through the real fp32 ONNX model, Clean channel (`CloakBreak / legacy`):

| Clip | Ground truth | CloakBreak verdict and max score | Legacy verdict and max score |
| :--- | :--- | :--- | :--- |
| kokoro_00483 | Clone, unseen Kokoro | Clone, 1.000 | Real, 0.080 |
| kokoro_00069 | Clone, unseen Kokoro | Clone, 0.998 | Real, 0.074 |
| kokoro_00454 | Clone, unseen Kokoro | Clone, 0.996 | Real, 0.070 |
| LibriSpeech 8463-294828-0031 | Real | Real, 0.001 | Real, 0.078 |
| LibriSpeech 8455-210777-0040 | Real | Real, 0.064 | Real, 0.123 |
| LibriSpeech 672-122797-0057 | Real | Real, 0.001 | Real, 0.277 |

The contrast is the demo story: all three unseen Kokoro clips pass CloakBreak's high threshold while the legacy replay-attack detector still calls them real. These six clips are illustrative, not the evaluation.

More real captures: [Kokoro mobile](docs/screenshots/real-samples-kokoro-mobile.png), [LibriSpeech desktop](docs/screenshots/real-samples-librispeech-desktop.png), [LibriSpeech mobile](docs/screenshots/real-samples-librispeech-mobile.png), [upload desktop](docs/screenshots/real-upload-desktop.png), [upload mobile](docs/screenshots/real-upload-mobile.png), [busy-queue desktop](docs/screenshots/real-busy-desktop.png), [busy-queue mobile](docs/screenshots/real-busy-mobile.png).

## Public Demo

A temporary public demo can be exposed with a Cloudflare quick tunnel:

```bash
CLOAKBREAK_BACKEND=onnx \
CLOAKBREAK_MODEL_PATH=artifacts/session2/onnx/cloakbreak_fp32.onnx \
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8765

bash scripts/public_tunnel.sh
```

The tunnel script prints a one-line install command if `cloudflared` is missing and refuses to run when the clone endpoint is enabled. Share only the printed `trycloudflare.com` URL and stop the tunnel when the demo is over.

## Safety, Privacy & Guardrails

1. The voice-clone endpoint is off by default (`ENABLE_CLONE_ENDPOINT=false`), token-protected when enabled, and not part of the public demo.
2. Cloning was used to build training data; the public application is a detector, not a cloning service.
3. Chatterbox's watermark was disabled in training data so the model could not use watermark presence as the shortcut label. Kokoro was held out and its prompts are disjoint from training prompts.
4. Try samples are six allowlisted IDs only; clients cannot supply server file paths. Uploads are capped at 50 MB and at most the first 60 seconds are analyzed.
5. Link analysis accepts only http/https URLs whose resolved addresses are public unicast. Redirect targets are not revalidated after yt-dlp starts, so redirect-based SSRF is a known residual risk.
6. File, sample and link analyses share one FIFO worker. Only one live-mic session is accepted at a time; other clients receive explicit busy messages.
7. Live-mic audio is not stored by default. Debug capture is opt-in and writes to the gitignored `results/live_capture/` directory.
8. A verdict is a risk signal, not a forensic determination. The attention view shows model focus, not which syllable is fake.

## Engineering Highlights (Verified)

Session 2 benchmark, torch fp32 on one RTX 3090; EER percentages, lower is better. The legacy detector is [`Vansh180/deepfake-audio-wav2vec2`](https://huggingface.co/Vansh180/deepfake-audio-wav2vec2), evaluated on the same clips.

| Evaluation slice | Clips | Legacy EER | CloakBreak EER | CloakBreak AUROC |
| :--- | :---: | :---: | :---: | :---: |
| test_clean | 590 | 40.00% | 3.73% | 0.9905 |
| test_opus_16k | 590 | 41.36% | 5.76% | 0.9866 |
| test_phone_8k | 590 | 46.10% | 9.15% | 0.9603 |
| test_noise_10db | 590 | 63.39% | 16.61% | 0.8730 |
| clean_real_vs_kokoro_clean, unseen TTS | 600 | 59.00% | 6.33% | 0.9822 |
| clean_real_vs_kokoro_opus_16k, unseen TTS | 600 | 58.17% | 5.67% | 0.9837 |
| unseen_kokoro_opus_16k, wild real vs Kokoro | 600 | 88.00% | 3.33% | 0.9958 |

Measured operating facts:

- Threshold **0.9526** was selected on validation data only: validation FPR 4.93%, validation TPR 88.12%. Test data was not used for selection.
- At that threshold, clean human speech test FPR was 4.67%; test_clean TPR was 87.80%.
- Training took 8 epochs × 682 steps on one RTX 3090, at 62–71 s per epoch. Best validation EER was 8.67%.
- fp32 ONNX on the 2-vCPU Oracle ARM VM reproduced validation AUROC 0.9740 and test_clean EER 3.73%.
- CPU latency per 2.5 s window on that VM: p50 702.1 ms, p95 1218.8 ms (`results/latency_oracle_arm_fp32.json`).
- Two-minute real-time live stream on the same VM: verdict lag p50 681.3 ms, p95 741.5 ms, max 796.5 ms; lag did not grow across the stream (`results/live_lag_oracle_arm_fp32.json`).
- Browser anti-alias resampler test: energy leaking back from above 8.5 kHz was −96.3 dB versus 0.0 dB for the old decimation path (`tests/test_resampler_js.py`).
- 106 CPU tests pass with the pinned CPU dependency set.

## Honest Limits

1. **Short clips are at chance.** EER is 52.54% at 0.5 s and 35.59% at 0.8 s. The demo waits for at least 2 s before making a live decision.
2. **Noise hurts.** EER rises to 16.61% at 10 dB SNR and 21.02% at 5 dB SNR.
3. **Unseen-cloner evidence is narrow.** Kokoro is the only unseen TTS engine tested. The cleaner comparison is LibriSpeech real speech versus Kokoro: 6.33% EER clean and 5.67% after Opus. The better-looking `unseen_kokoro_*` slices pair noisy in-the-wild real speech with cleaner Kokoro output, so channel differences help.
4. **The high threshold is a trade-off.** At 0.5, 18.17% of clean human test clips are flagged; 0.9526 reduces that to 4.67% but lowers test_clean TPR to 87.80%.
5. **The baseline is weak by design.** It is a legacy detector trained for ASVspoof replay attacks, not a state-of-the-art neural-TTS comparator. It is included to show why old detectors miss modern clones.
6. **INT8 is not shipped.** Dynamic INT8 quantization dropped validation AUROC from 0.9740 to 0.8680, so the demo uses fp32 ONNX.
7. **Channel shortcuts are reduced, not gone.** A trivial four-feature classifier reaches AUROC 0.7084 on test model windows. The rolloff-matched slice is 6.78% EER, so spectral rolloff alone does not explain the model.
8. **Live decisions are not instantaneous.** On the 2-vCPU ARM VM, fp32 inference takes about 0.63–0.70 s per window and verdict lag is about 0.68–0.74 s. The live scorer drops stale windows rather than letting lag grow.
9. **Live mic can false-alarm on unfamiliar voices and microphones.** On the builder's AB17X headset, 12 of 55 real-voice windows scored at or above threshold: 21.8% of all windows and 26.7% of windows passed by the speech gate. Causes were not isolated; noise level and microphone response are plausible contributors. Details are in `results/live_mic_headset_ab17x_grid.json`.
10. **One model, one seed, about 600 clips per slice.** There are no confidence intervals, and Opus results vary slightly with the ffmpeg/libopus build.
11. **Self-clone demo is a seen generator.** The demo video's self-clone was made with Chatterbox Turbo from 10 seconds of the builder's own voice, with the watermark turned off. Chatterbox clones are in the training data, so this is not an unseen-cloner test. Each clip was scored on a single window.
12. **Noisy rooms can flag a real voice.** In a noisy-room live-mic take, CloakBreak flagged the builder's real voice as CLONE. This is the same limit as #2 and #9.

## Repository Structure

```text
cloakbreak/
├── app/main.py                    FastAPI app, analysis API, WebSocket, static web host
├── web/                           React + TypeScript + Tailwind interface
│   ├── src/components/            Face-off, samples, upload/link, live mic, timeline, attention
│   ├── src/audio/                 16 kHz anti-alias resampling fallback
│   └── package-lock.json          Exact frontend dependency lock
├── src/                           Training, evaluation, inference, calibration, live scoring
├── scripts/                       Vast sessions, benchmarks, screenshots, replay and demo helpers
├── tests/                         CPU test suite
├── results/                       Measured JSON/Markdown evidence used by the app and README
│   └── session2/                  Training, evaluation, shortcut-audit and parity outputs
├── docs/screenshots/              Eight real application captures, desktop and mobile
├── requirements-cpu.txt           Pinned CPU/runtime dependencies
├── requirements-gpu.txt           Direct GPU dependencies
├── requirements-gpu.lock          Full transitive GPU training lock
└── pyproject.toml                 pytest configuration
```

## Local Development & Verification

```bash
# frontend checks
cd web && npm ci && npm run lint && npm run build && cd ..

# backend and pipeline tests
.venv/bin/python -m pytest -q
bash -n scripts/*.sh

# restore clips for full local evaluation (private dataset access required)
.venv/bin/python -m src.restore_dataset \
  --repo Cipoklean/cloakbreak-data-v1 \
  --out-dir data/cloakbreak_v1 --splits val,test

# regenerate real screenshots and Try samples measurements
uv run --with playwright==1.65.2 python scripts/render_screenshots.py

# reproduce CPU threshold calibration
.venv/bin/python -m src.calibrate \
  --manifest data/cloakbreak_v1/manifest.jsonl \
  --backend onnx --model-path artifacts/session2/onnx/cloakbreak_fp32.onnx \
  --target-fpr 0.05 --max-per-slice 600 \
  --out results/threshold_calibration.json
```

## Credits

UI styling was informed by [`taste-skill`](https://github.com/Leonxlnx/taste-skill) (MIT).

## Disclaimer / Attribution

CloakBreak is a research demo, not a forensic tool. Data and models used:

- [`SpeechAntiSpoofingBenchmarks/InTheWild`](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/InTheWild) (Apache-2.0)
- [`openslr/librispeech_asr`](https://huggingface.co/datasets/openslr/librispeech_asr) (CC-BY-4.0)
- [`agentlans/high-quality-english-sentences`](https://huggingface.co/datasets/agentlans/high-quality-english-sentences) (ODC-BY)
- [`ResembleAI/chatterbox`](https://huggingface.co/ResembleAI/chatterbox) (MIT)
- [`hexgrad/Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0)
- [`microsoft/wavlm-base-plus`](https://huggingface.co/microsoft/wavlm-base-plus)
- [`Vansh180/deepfake-audio-wav2vec2`](https://huggingface.co/Vansh180/deepfake-audio-wav2vec2) (MIT)

The non-commercial fallback TTS repos listed during planning were not used.
