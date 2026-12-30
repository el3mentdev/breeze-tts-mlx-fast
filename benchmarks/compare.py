"""A/B: production path (upstream + cfg_batch) vs fast_gen.

1. greedy equivalence (temperature 0): same codec frames?
2. speed at the server's settings (temp 0.9, seed 0, stream, 0.5 s chunks), interleaved
   control / candidate / control ... so drift from background GPU load hits both equally.

    python benchmarks/compare.py --reps 3
"""
import statistics as st
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_audio.tts import load

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cfg_batch  # noqa: E402
import breeze_tts_mlx_fast as fast_gen  # noqa: E402

import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--reps", type=int, default=3)
parser.add_argument("--reference", type=Path, help="Your own WAV with a matching .txt transcript")
args = parser.parse_args()
if args.reps < 1:
    parser.error("reps must be positive")
reps = args.reps
wav = str(args.reference) if args.reference else None
ref_text = args.reference.with_suffix(".txt").read_text().strip() if wav else None
m = load("mlx-community/Breeze-TTS-2-mlx-8bit")
SR = m.sample_rate

LINES = [
    ("plain", "The road north is long, and the snow will not wait for us, so we should leave before the sun comes up.", None),
    ("directed", "Are you hearing us? Stand where you are and lay down your arms, every one of you.", "Shouted across a field, furious."),
]
IMPLS = {"prod": cfg_batch.generate, "fast": fast_gen.generate}


def kw(text, instruct, temperature):
    n = len(text.split())
    return dict(text=text, ref_audio=wav, ref_text=ref_text, instruct=instruct,
                cfg_scale=4.0 if instruct else None, max_tokens=int(min(750, max(120, n * 0.9 * 12))),
                seed=0, stream=True, streaming_interval=0.5, temperature=temperature)


def run(impl, text, instruct, temperature=0.9):
    t0 = time.perf_counter()
    first = None
    parts = []
    frames = 0
    for r in IMPLS[impl](m, **kw(text, instruct, temperature)):
        if first is None:
            first = time.perf_counter() - t0
        parts.append(np.asarray(r.audio, dtype=np.float32))
        frames += r.token_count
    dt = time.perf_counter() - t0
    mx.clear_cache()
    return np.concatenate(parts), dt, first, frames


# warm both (also fills fast_gen's reference cache, as a running server would have)
for name, text, ins in LINES:
    for impl in IMPLS:
        run(impl, "Hello there.", ins)

print("== greedy equivalence (temperature 0)")
for name, text, ins in LINES:
    a, *_ , fa = run("prod", text, ins, 0.0)
    b, *_ , fb = run("fast", text, ins, 0.0)
    n = min(len(a), len(b))
    close = np.mean(np.abs(a[:n] - b[:n]) < 1e-2)
    corr = np.corrcoef(a[:n], b[:n])[0, 1] if n else float("nan")
    print(f"{name:9s} prod {fa} frames / fast {fb} frames  samples within 1e-2: {close:.1%}  corr {corr:.4f}", flush=True)
print("== speed (temp 0.9, seed 0), interleaved prod/fast")
res = {(n, i): [] for n, _, _ in LINES for i in IMPLS}
for rep in range(reps):
    for name, text, ins in LINES:
        order = ["prod", "fast"] if rep % 2 == 0 else ["fast", "prod"]
        for impl in order:
            a, dt, first, frames = run(impl, text, ins)
            res[(name, impl)].append((len(a) / SR / dt, frames / dt, first, len(a) / SR))
            print(f"  rep{rep} {name:9s} {impl}: {len(a)/SR:4.1f}s audio in {dt:4.1f}s = {len(a)/SR/dt:4.2f}x RT,"
                  f" {frames/dt:5.1f} frames/s, first audio {first:.2f}s", flush=True)

print("== medians")
for name, _, _ in LINES:
    p = res[(name, "prod")]
    f = res[(name, "fast")]
    mp, mf = st.median(x[1] for x in p), st.median(x[1] for x in f)
    print(f"{name:9s} prod {mp:5.1f} fr/s ({st.median(x[0] for x in p):.2f}x RT, first {st.median(x[2] for x in p):.2f}s)"
          f" | fast {mf:5.1f} fr/s ({st.median(x[0] for x in f):.2f}x RT, first {st.median(x[2] for x in f):.2f}s)"
          f" | speedup {mf/mp:.2f}x")
