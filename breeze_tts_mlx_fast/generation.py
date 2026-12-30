"""Faster streamed generation for mlx-audio's Breeze TTS 2.

Upstream `Model.generate` spends most of a frame on overhead rather than on reading weights:

1. The depth decoder has no KV cache: each of the 15 codebook steps re-runs the whole prefix
   (up to 16 positions through 12 layers), so late steps cost ~2x early ones.
2. Every sampled token is pulled to the host with `.item()`: 16 GPU<->Python round trips per frame,
   each one leaving the GPU idle while Python builds the next step's graph.
3. Directed lines (instruct + cfg_scale) run the guided and unguided passes one after another.
4. Every request re-encodes the reference wav with the codec encoder and re-runs the text encoder
   over the reference transcript (twice for a directed line).

Here a frame is one lazy graph: the first codebook and all fifteen depth tokens are sampled on the
GPU, the depth decoder keeps a per-frame KV cache, and guided/unguided run as one batch of two (the
batching from cfg_batch.py). The host reads back only the first codebook, to spot EOS, and does
that one frame behind: frame t+1 is queued before frame t is checked, so the GPU never waits on
Python. If frame t turns out to be EOS the speculative frame is thrown away. The reference part of
the prompt is cached per (wav path, mtime, transcript, speaker).

Same sampling (temperature / top-p / top-k, same masks) as upstream; repetition_penalty != 1 and
non-streamed calls fall back to upstream untouched.

    from breeze_tts_mlx_fast import generate
    chunks = generate(model, text="Hello.", stream=True)
"""

from __future__ import annotations

import os
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Generator, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx_audio.lm.models.cache import KVCache
from mlx_audio.lm.sample_utils import make_sampler
from mlx_audio.tts.models.base import GenerationResult
from mlx_audio.tts.models.breeze_tts import breeze_tts as bt

_upstream_generate = bt.Model.generate
_REF_CACHE_SIZE = 32


# --------------------------------------------------------------------------- prompt (reference cache)

def _ref_key(model: "bt.Model", voice, ref_audio, ref_text):
    if not isinstance(ref_audio, (str, Path)):
        return None
    try:
        st = os.stat(ref_audio)
    except OSError:
        return None
    return (str(ref_audio), st.st_mtime_ns, st.st_size, ref_text, model._speaker(voice))


def _prompt_embeddings(model: "bt.Model", text: str, *, voice, instruct, ref_audio, ref_text) -> mx.array:
    """`Model._prompt_embeddings`, with the reference half (transcript + codes + EOS frame) cached."""
    if isinstance(ref_audio, (list, tuple)) and len(ref_audio) == 1:
        ref_audio = ref_audio[0]
    if isinstance(ref_text, (list, tuple)) and len(ref_text) == 1:
        ref_text = ref_text[0]
    key = _ref_key(model, voice, ref_audio, ref_text) if ref_audio is not None and ref_text else None
    if key is None:
        return model._prompt_embeddings(text, voice=voice, instruct=instruct, ref_audio=ref_audio, ref_text=ref_text)

    cache: OrderedDict = model.__dict__.setdefault("_fast_ref_cache", OrderedDict())
    ref = cache.get(key)
    if ref is None:
        speaker = model._speaker(voice)
        text_ids = model._text_ids(f"{speaker}{ref_text}")
        codes = model._encode_reference(ref_audio)
        eos = mx.full((1, 1, model.num_codebooks), model.config.codebook_eos_token_id)
        ref = mx.concatenate([
            model.text_encoder_proj(model.text_encoder(text_ids[None, :])),
            model.backbone_model.embed_tokens(codes),
            model.backbone_model.embed_tokens(eos),
        ], axis=1)
        mx.eval(ref)
        cache[key] = ref
        while len(cache) > _REF_CACHE_SIZE:
            cache.popitem(last=False)
    else:
        cache.move_to_end(key)

    speaker = model._speaker(voice)
    target = f"{speaker}<ins_bos>{instruct}<ins_eos>{text}" if instruct else f"{speaker}{text}"
    tgt = model.text_encoder_proj(model.text_encoder(model._text_ids(target)[None, :]))
    return mx.concatenate([ref, tgt], axis=1)


# --------------------------------------------------------------------------- masks for the CFG batch

def _prefill_mask(length: int, pads: list[int]) -> mx.array:
    """causal, blind to each row's left padding; a padding position sees only itself (no empty rows)"""
    q = mx.arange(length)[:, None]
    k = mx.arange(length)[None, :]
    return mx.stack([((k <= q) & (k >= p)) | (k == q) for p in pads])[:, None, :, :]


def _step_mask(length: int, pads: list[int]) -> mx.array:
    k = mx.arange(length)[None, :]
    return mx.stack([k >= p for p in pads])[:, None, :, :]


def _backbone(model: "bt.Model", cache, mask, *, input_ids=None, input_embeddings=None) -> mx.array:
    bb = model.backbone_model
    hidden = input_embeddings if input_embeddings is not None else bb.embed_tokens(input_ids)
    for layer, layer_cache in zip(bb.layers, cache):
        hidden = layer(hidden, mask, layer_cache)
    return bb.norm(hidden)


# --------------------------------------------------------------------------- one segment

class _Segment:
    def __init__(self, model: "bt.Model", cond: mx.array, uncond: Optional[mx.array], scale: float, sampler):
        self.m = model
        self.scale = scale
        self.sampler = sampler
        self.cfg = uncond is not None
        self.cache = model.backbone_model.make_cache()
        dm = model.depth_decoder.model
        self.dm = dm
        self.heads = model.depth_decoder.codebooks_head.weight
        V = model.vocab_size
        self.V = V
        reserved = mx.arange(V + 1)
        reserved = (reserved >= model.config.codec_vocab_size) & (reserved < V)
        neg = mx.array(-mx.inf, dtype=mx.float32)
        self.mask_first = mx.where(reserved, neg, mx.array(0.0, mx.float32))          # [V+1] keeps EOS
        self.mask_depth = self.mask_first[:V]                                         # [V]
        if self.cfg:
            length = max(cond.shape[1], uncond.shape[1])
            self.pads = [length - cond.shape[1], length - uncond.shape[1]]

            def padded(e, pad):
                return mx.concatenate([mx.zeros((1, pad, e.shape[2]), e.dtype), e], axis=1) if pad else e

            prompt = mx.concatenate([padded(cond, self.pads[0]), padded(uncond, self.pads[1])], axis=0)
            self.hidden = _backbone(model, self.cache, _prefill_mask(length, self.pads), input_embeddings=prompt)[:, -1, :]
        else:
            self.hidden = model.backbone_model(input_embeddings=cond, cache=self.cache)[:, -1, :]
        self.B = self.hidden.shape[0]

    def _guide(self, logits: mx.array) -> mx.array:
        if not self.cfg:
            return logits
        return logits[1:2] + self.scale * (logits[0:1] - logits[1:2])

    def _pick(self, logits: mx.array, mask: mx.array) -> mx.array:
        logits = self._guide(logits).astype(mx.float32) + mask
        return self.sampler(nn.log_softmax(logits, axis=-1))  # [1]

    def frame(self, hidden: mx.array):
        """lazy graph for one frame: (first codebook [1], all 16 codebooks [16], next backbone hidden)"""
        m, dm, B, V = self.m, self.dm, self.B, self.V
        first = self._pick(m.lm_head(hidden), self.mask_first)
        tokens = [first]
        bb = hidden if dm.backbone_hidden_state_projector is None else dm.backbone_hidden_state_projector(hidden)
        tok = mx.broadcast_to(dm.embed_tokens(first)[:, None, :], (B, 1, dm.audio_embed_size))
        x = mx.concatenate([bb[:, None, :].astype(tok.dtype), tok], axis=1)
        dcache = [KVCache() for _ in dm.layers]
        for k in range(m.num_codebooks - 1):
            h = dm.inputs_embeds_projector(x)
            mask = "causal" if h.shape[1] > 1 else None
            for layer, c in zip(dm.layers, dcache):
                h = layer(h, mask, c)
            h = dm.norm(h[:, -1, :])
            t = self._pick(h @ self.heads[k], self.mask_depth)
            tokens.append(t)
            if k < m.num_codebooks - 2:
                x = mx.broadcast_to(dm.embed_tokens(t + (k + 1) * V)[:, None, :], (B, 1, dm.audio_embed_size))
        frame = mx.concatenate(tokens).astype(mx.int32)  # [16]
        ids = mx.broadcast_to(frame[None, None, :], (B, 1, frame.shape[0]))
        if self.cfg:
            nxt = _backbone(m, self.cache, _step_mask(self.cache[0].offset + 1, self.pads), input_ids=ids)
        else:
            nxt = m.backbone_model(input_ids=ids, cache=self.cache)
        return first, frame, nxt[:, -1, :]


# --------------------------------------------------------------------------- generate

def _segments(text: str, split_pattern: Optional[str]) -> list[str]:
    """exactly upstream's segmentation"""
    if split_pattern:
        try:
            raw = [s.strip() for s in re.split(split_pattern, text) if s.strip()]
        except Exception:
            raw = [s.strip() for s in text.split(split_pattern) if s.strip()]
        out: list[str] = []
        for s in raw:
            out.extend(bt._split_long_segment(s))
    else:
        out = [text.strip()] if text.strip() else []
    return out or [text]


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
    if not stream or repetition_penalty != 1.0:
        yield from _upstream_generate(
            self, text=text, voice=voice, instruct=instruct, ref_audio=ref_audio, ref_text=ref_text,
            cfg_scale=cfg_scale, max_tokens=max_tokens, temperature=temperature, top_p=top_p, top_k=top_k,
            repetition_penalty=repetition_penalty, seed=seed, stream=stream,
            streaming_interval=streaming_interval, split_pattern=split_pattern, **rest,
        )
        return
    if seed is not None:
        mx.random.seed(seed)
    if max_tokens <= 0 or streaming_interval <= 0:
        raise ValueError("max_tokens and streaming_interval must be positive.")
    if temperature < 0 or not 0 <= top_p <= 1 or top_k < 0:
        raise ValueError("invalid sampling parameters")

    decode_rate = getattr(self.audio_tokenizer, "decode_upsample_rate", None)
    if decode_rate is None:
        decode_rate = getattr(getattr(self.audio_tokenizer, "decoder", None), "decode_upsample_rate", None)
    if not decode_rate or decode_rate <= 0:
        raise ValueError("Breeze audio tokenizer has no valid decode rate")
    chunk_frames = max(1, int(streaming_interval * self.sample_rate / decode_rate))
    # top-k is clamped to the distribution as upstream does; both distributions (2052 / 2051) exceed 50
    eff_k = top_k if top_k and top_k < self.vocab_size else 0
    sampler = make_sampler(temp=temperature, top_p=top_p, top_k=eff_k)
    use_cfg = bool(instruct) and cfg_scale not in (None, 1.0)
    scale = 1.0 if cfg_scale is None else float(cfg_scale)
    decoder = self.audio_tokenizer.decoder
    segments = _segments(text, split_pattern)

    for seg_idx, seg_text in enumerate(segments):
        last_segment = seg_idx == len(segments) - 1
        started = time.perf_counter()
        kw = dict(voice=voice, ref_audio=ref_audio, ref_text=ref_text)
        cond = _prompt_embeddings(self, seg_text, instruct=instruct, **kw)
        uncond = _prompt_embeddings(self, seg_text, instruct=None, **kw) if use_cfg else None
        seg = _Segment(self, cond, uncond, scale, sampler)
        decoder.reset_streaming_state()

        def result(audio: mx.array, count: int, final: bool) -> GenerationResult:
            mx.eval(audio)
            samples = audio.shape[0]
            elapsed = time.perf_counter() - started
            return GenerationResult(
                audio=audio, samples=samples, sample_rate=self.sample_rate, segment_idx=seg_idx,
                token_count=count, audio_duration=f"00:00:{samples / self.sample_rate:06.3f}",
                real_time_factor=elapsed / max(samples / self.sample_rate, 1e-6),
                prompt={"tokens": count, "tokens-per-sec": count / elapsed if elapsed > 0 else 0.0},
                audio_samples={"samples": samples, "samples-per-sec": samples / elapsed if elapsed > 0 else 0.0},
                processing_time_seconds=elapsed, peak_memory_usage=mx.get_peak_memory() / 1e9,
                is_streaming_chunk=True, is_final_chunk=final and last_segment,
            )

        def decode(frames: list[mx.array]) -> mx.array:
            codes = mx.stack(frames)[None, :, :]  # [1, T, 16]
            return self._audio_vector(decoder.streaming_step(mx.transpose(codes, (0, 2, 1))))

        pending: list[mx.array] = []
        n_frames = 0
        cur = seg.frame(seg.hidden)
        mx.async_eval(*cur)
        for i in range(max_tokens):
            nxt = None
            if i + 1 < max_tokens:
                nxt = seg.frame(cur[2])  # queued before we look at cur: the GPU never waits on Python
                mx.async_eval(*nxt)
            if cur[0].item() == self.vocab_size:  # EOS (the speculative frame is dropped)
                break
            n_frames += 1
            pending.append(cur[1])
            if len(pending) >= chunk_frames:
                yield result(decode(pending), len(pending), final=False)
                pending = []
            if nxt is None:
                break
            cur = nxt

        if n_frames == 0:
            decoder.reset_streaming_state()
            yield result(self._empty_audio(), 0, final=True)
            continue
        if pending:
            audio = decode(pending)
            decoder.reset_streaming_state()
            yield result(audio, len(pending), final=True)
        else:
            decoder.reset_streaming_state()
