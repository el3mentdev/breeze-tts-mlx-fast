# Breeze TTS 2 · Fast streaming on Apple Silicon

Stream speech from [Breeze TTS 2](https://huggingface.co/mlx-community/Breeze-TTS-2-mlx-8bit) with a cached depth decoder, batched classifier-free guidance and GPU-side sampling. The optimized generator works with an existing [mlx-audio](https://github.com/Blaizzy/mlx-audio) model. Call it directly to keep the rest of your application unchanged.

| M5 Max, median of three runs | Reference | Fast | Speedup |
|---|---:|---:|---:|
| Plain speech | 15.3 frames/s | 30.8 frames/s | **2.01×** |
| Directed speech, CFG 4 | 12.4 frames/s | 30.0 frames/s | **2.42×** |
| First audio, plain | 540 ms | 280 ms | |
| First audio, directed | 700 ms | 300 ms | |

## Try it

Use an Apple Silicon Mac and Python 3.12. The first smoke test downloads model weights if absent.

```bash
git clone https://github.com/el3mentdev/breeze-tts-mlx-fast.git
cd breeze-tts-mlx-fast
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
python smoke.py
```

The smoke test exercises plain and directed streaming in memory. To integrate the generator, consume each chunk as it arrives.

```python
from mlx_audio.tts import load
from breeze_tts_mlx_fast import generate

model = load("mlx-community/Breeze-TTS-2-mlx-8bit")
for chunk in generate(model, text="The train leaves in five minutes.",
                      instruct="Calm and clear.", cfg_scale=4.0,
                      stream=True, streaming_interval=0.5, seed=0):
    print(chunk.sample_rate, chunk.audio.shape)
```

Pass `chunk.audio` to your playback or file writer. Non-streaming generation and repetition penalties other than 1 use the original implementation. Consume one request at a time per model because the audio decoder has mutable streaming state.

## Run your own comparison

```bash
python benchmarks/compare.py --reps 3
# Optional reference conditioning with your own recording and a matching sample.txt
python benchmarks/compare.py --reps 3 --reference /path/to/sample.wav
```

The benchmark alternates execution order after warmup. The reference uses mlx-audio with [batched guidance](benchmarks/cfg_batch.py) for directed speech. The original table used a warm reference clip, temperature 0.9, seed 0 and half-second streaming intervals on an M5 Max running on battery with other GPU work active. The comparison prints first audio, frames per second and audio seconds per wall second. Absolute rates depend on load and prompt length.

The original quality check transcribed 36 renders per path with Whisper large-v3-turbo, covering three reference voices, four lines and three seeds. Mean word error rates were 1.0% for the reference and 1.5% for the fast path. Neither had a line above 20%. This small sample does not establish equivalent quality. Floating-point changes can alter greedy output. The comparison prints waveform diagnostics to help investigate differences.

## Why it helps

- The backbone predicts the first codebook. Each of the remaining 15 depth steps reuses a per-frame KV cache.
- Sampling stays on the GPU. The next frame is queued before the host checks for end of speech.
- Guided and unguided prompts share a batch with masks for unequal lengths.
- When given a reference path and transcript, the model keeps up to 32 reference embeddings in memory. Release the model to discard them.

The project targets mlx-audio 0.5.3 and MLX 0.32.2, including internal Breeze interfaces. It includes no recordings or model weights. Only use reference material you have permission to use. See [MIT](LICENSE) and [upstream notices](MLX-AUDIO-LICENSE).
