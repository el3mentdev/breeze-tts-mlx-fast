"""Batched classifier-free guidance for mlx-audio's Breeze TTS 2.

Upstream `Model.generate` runs a directed line (instruct + cfg_scale) as two batch-1 models side by
side: the backbone and all fifteen depth-decoder steps of every frame run once with the direction and
once without. Every step there is memory-bound (8-bit weights read for a single row), so the second
pass costs nearly as much as the first and directed lines generate at ~0.65x real time.

This runs both as one batch of two. The two prompts differ in length (only one carries the
direction), so the shorter is left-padded and its padding masked out; RoPE only sees relative
positions, so shifting a row's positions by the padding leaves its attention unchanged.

Lines without a direction go through the upstream code untouched.

    from cfg_batch import generate
"""

from __future__ import annotations

import time
from typing import Generator, Optional

import mlx.core as mx
from mlx_audio.tts.models.base import GenerationResult
from mlx_audio.tts.models.breeze_tts import breeze_tts as bt

_upstream_generate = bt.Model.generate


def _depth_tokens_cfg(model: "bt.Model", first: int, hidden: mx.array, scale: float, sampling: dict) -> list[int]:
    """`Model._depth_tokens` for a [cond, uncond] batch: one depth-decoder pass per codebook, not two."""
    tokens = [0, first]
    for _ in range(model.num_codebooks - 1):
        ids = mx.array(tokens, dtype=mx.int32)[None, :]
        both = model.depth_decoder.next_logits(mx.concatenate([ids, ids], axis=0), hidden)
        logits = both[1:2] + scale * (both[0:1] - both[1:2])
        logits = model._mask_reserved_codec_logits(logits)
        tokens.append(model._sample(logits, **sampling))
    return tokens[1:]


def _prefill_mask(length: int, pads: list[int]) -> mx.array:
    """causal, blind to each row's left padding; a padding position sees only itself (no empty rows: no NaN)"""
    q = mx.arange(length)[:, None]
    k = mx.arange(length)[None, :]
    rows = [((k <= q) & (k >= p)) | (k == q) for p in pads]
    return mx.stack(rows)[:, None, :, :]


def _step_mask(length: int, pads: list[int]) -> mx.array:
    """one new position per row, seeing everything but its row's padding"""
    k = mx.arange(length)[None, :]
    return mx.stack([k >= p for p in pads])[:, None, :, :]


def _backbone(model: "bt.Model", mask: mx.array, cache, *, input_ids=None, input_embeddings=None) -> mx.array:
    """`_Backbone.__call__` with an explicit (per-row padding) mask"""
    bb = model.backbone_model
    hidden = input_embeddings if input_embeddings is not None else bb.embed_tokens(input_ids)
    for layer, layer_cache in zip(bb.layers, cache):
        hidden = layer(hidden, mask, layer_cache)
    return bb.norm(hidden)


def generate(
    self: "bt.Model",
    text: str,
    voice: Optional[str] = None,
    instruct: Optional[str] = None,
    ref_audio=None,
    ref_text: Optional[str] = None,
    cfg_scale: Optional[float] = None,
    max_tokens: int = 750,
    temperature: float = 0.9,
    top_p: float = 1.0,
    top_k: int = 50,
    repetition_penalty: float = 1.0,
    seed: Optional[int] = None,
    stream: bool = False,
    streaming_interval: float = 2.0,
    split_pattern: Optional[str] = "\n",
    **rest: object,
) -> Generator[GenerationResult, None, None]:
    args = dict(
        text=text, voice=voice, instruct=instruct, ref_audio=ref_audio, ref_text=ref_text, cfg_scale=cfg_scale,
        max_tokens=max_tokens, temperature=temperature, top_p=top_p, top_k=top_k,
        repetition_penalty=repetition_penalty, seed=seed, stream=stream,
        streaming_interval=streaming_interval, split_pattern=split_pattern, **rest,
    )
    # no guidance, a whole clip, or several segments: exactly as upstream
    if not instruct or cfg_scale in (None, 1.0) or not stream or (split_pattern and "\n" in text.strip()):
        yield from _upstream_generate(self, **args)
        return
    segments = bt._split_long_segment(text.strip())
    if len(segments) != 1:
        yield from _upstream_generate(self, **args)
        return
    if seed is not None:
        mx.random.seed(seed)
    if streaming_interval <= 0 or max_tokens <= 0:
        raise ValueError("streaming_interval and max_tokens must be positive.")

    decode_rate = getattr(self.audio_tokenizer, "decode_upsample_rate", None)
    if decode_rate is None:
        decode_rate = getattr(getattr(self.audio_tokenizer, "decoder", None), "decode_upsample_rate", None)
    if not decode_rate or decode_rate <= 0:
        raise ValueError("Breeze audio tokenizer has no valid decode rate")
    chunk_frames = max(1, int(streaming_interval * self.sample_rate / decode_rate))
    sampling = dict(temperature=temperature, top_p=top_p, top_k=top_k)
    scale = float(cfg_scale)
    segment = segments[0]
    started = time.perf_counter()

    cond = self._prompt_embeddings(segment, voice=voice, instruct=instruct, ref_audio=ref_audio, ref_text=ref_text)
    uncond = self._prompt_embeddings(segment, voice=voice, instruct=None, ref_audio=ref_audio, ref_text=ref_text)
    length = max(cond.shape[1], uncond.shape[1])
    pads = [length - cond.shape[1], length - uncond.shape[1]]

    def padded(e: mx.array, pad: int) -> mx.array:
        return mx.concatenate([mx.zeros((1, pad, e.shape[2]), e.dtype), e], axis=1) if pad else e

    prompt = mx.concatenate([padded(cond, pads[0]), padded(uncond, pads[1])], axis=0)
    cache = self.backbone_model.make_cache()
    hidden = _backbone(self, _prefill_mask(length, pads), cache, input_embeddings=prompt)[:, -1, :]

    frames: list[list[int]] = []
    pending: list[list[int]] = []
    self.audio_tokenizer.decoder.reset_streaming_state()

    def result(audio: mx.array, count: int, final: bool) -> GenerationResult:
        mx.eval(audio)
        samples = audio.shape[0]
        elapsed = time.perf_counter() - started
        return GenerationResult(
            audio=audio,
            samples=samples,
            sample_rate=self.sample_rate,
            segment_idx=0,
            token_count=count,
            audio_duration=f"00:00:{samples / self.sample_rate:06.3f}",
            real_time_factor=elapsed / max(samples / self.sample_rate, 1e-6),
            prompt={"tokens": count, "tokens-per-sec": count / elapsed if elapsed > 0 else 0.0},
            audio_samples={"samples": samples, "samples-per-sec": samples / elapsed if elapsed > 0 else 0.0},
            processing_time_seconds=elapsed,
            peak_memory_usage=mx.get_peak_memory() / 1e9,
            is_streaming_chunk=True,
            is_final_chunk=final,
        )

    for _ in range(max_tokens):
        both = self.lm_head(hidden)
        logits = both[1:2] + scale * (both[0:1] - both[1:2])
        logits = self._apply_repetition_penalty(logits, [f[0] for f in frames], repetition_penalty)
        logits = self._mask_reserved_codec_logits(logits)
        first = self._sample(logits, allow_eos=True, **sampling)
        if first == self.vocab_size:
            break
        frame = _depth_tokens_cfg(self, first, hidden, scale, sampling)
        frames.append(frame)
        pending.append(frame)
        if len(pending) >= chunk_frames:
            chunk = pending[:chunk_frames]
            del pending[:chunk_frames]
            codes = mx.array(chunk, dtype=mx.int32)[None, :, :]
            audio = self.audio_tokenizer.decoder.streaming_step(mx.transpose(codes, (0, 2, 1)))
            yield result(self._audio_vector(audio), len(chunk), final=False)
        ids = mx.array([frame, frame], dtype=mx.int32)[:, None, :]
        hidden = _backbone(self, _step_mask(cache[0].offset + 1, pads), cache, input_ids=ids)[:, -1, :]

    if not frames:
        self.audio_tokenizer.decoder.reset_streaming_state()
        yield result(self._empty_audio(), 0, final=True)
        return
    if pending:
        codes = mx.array(pending, dtype=mx.int32)[None, :, :]
        audio = self.audio_tokenizer.decoder.streaming_step(mx.transpose(codes, (0, 2, 1)))
        self.audio_tokenizer.decoder.reset_streaming_state()
        yield result(self._audio_vector(audio), len(pending), final=True)
    else:
        self.audio_tokenizer.decoder.reset_streaming_state()
