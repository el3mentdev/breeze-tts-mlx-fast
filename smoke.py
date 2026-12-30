"""Run both streaming paths on a short synthetic phrase without saving audio."""
import numpy as np
from mlx_audio.tts import load
from breeze_tts_mlx_fast import generate

model = load("mlx-community/Breeze-TTS-2-mlx-8bit")
for direction in (None, "Warm and calm."):
    chunks = list(generate(model, text="Welcome to the garden.", stream=True,
                           temperature=0, instruct=direction, cfg_scale=4,
                           streaming_interval=0.25, max_tokens=16))
    assert chunks and sum(c.samples for c in chunks) > 0
    assert all(np.isfinite(np.asarray(c.audio)).all() for c in chunks)
    print("directed" if direction else "plain", sum(c.samples for c in chunks), "samples")
