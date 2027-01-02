"""Stream ZONOS3-Small speech with independent guidance for each condition.

Adapted from MLX Audio's ZONOS3-Small Model._speak and Zyphra's guided
sampling. This implementation preserves inline directions and steps through
the prompts in sequence so they can use the same cache of experts.
See LICENSE and NOTICE for the original authors and terms.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
from mlx_audio.tts.models.zonos3_small import Model, prompt
from mlx_audio.tts.models.zonos3_small.config import FRAME_RATE, N_CODEBOOKS, TEXT_PAD
from mlx_audio.tts.models.zonos3_small.generation import AudioSpan, frame_budget
from mlx_audio.tts.models.zonos3_small.lm import LMState

_TAG = re.compile(r"\[[^\[\]\n]{1,80}\]")


def without_directions(text: str) -> str | None:
    """Remove delivery cues, keeping pauses, speakers and backchannels."""
    bare = _TAG.sub(lambda m: m[0] if prompt.SPECIAL_SURFACE.fullmatch(m[0]) else " ", text)
    if bare == text:
        return None
    return re.sub(r" +([,.!?;:])", r"\1", re.sub(r"[ \t]{2,}", " ", bare)).strip() or None


def prompts(model, text, voices, instructions, pauses, reference_cfg, instruction_cfg, tag_cfg):
    """Yield the full prompt, then one prompt per active condition with just that condition removed."""

    def layout(words, clips, directions):
        return prompt.tts(model._tokens(), words, clips, directions, pauses, x=model.lm.c.refcomp_x_tts)

    parts, turns = layout(text, voices, instructions)
    yield 1.0, parts, turns
    if voices and reference_cfg > 1:
        yield reference_cfg, *layout(text, [], instructions)
    if instructions and instruction_cfg > 1:
        yield instruction_cfg, *layout(text, voices, [])
    if tag_cfg > 1 and (bare := without_directions(text)):
        # Removing the only cue in a speaker's turn would put the prompts out of sync.
        if prompt._speaker_turns(text) and not prompt._speaker_turns(bare):
            return
        bare_parts, bare_turns = layout(bare, voices, instructions)
        if len(bare_turns) == len(turns):
            yield tag_cfg, bare_parts, bare_turns


@dataclass
class Sequence:
    state: LMState
    hidden: mx.array
    turns: list[tuple[list[int], str]]

    def advance(self, model, row, next_turn=None):
        rows = [row + [TEXT_PAD]]
        if next_turn is not None:
            ids, _ = self.turns[next_turn]
            rows.extend(prompt.text_row(t) for t in [prompt.END, *ids])
        self.hidden = model.lm.hidden(mx.array(rows, mx.int32), self.state)[-1]
        # Finish all reads before another sequence can replace an expert in a shared slot.
        mx.eval(self.hidden, self.state.arrays())


def guided_logits(logits, weights):
    """Apply the guidance deltas after the model's soft cap, before sampling."""
    full = logits[0]
    if len(logits) == 1:
        return full
    return full + (weights * (full[None] - mx.stack(logits[1:]))).sum(0)


def generate(
    model: Model,
    *,
    text,
    ref_audio,
    ref_text,
    instructions,
    pauses,
    reference_cfg,
    instruction_cfg,
    tag_cfg,
    max_frames,
    explicit_limit,
    report,
    temperature,
    top_p,
    seed,
    interval,
    check_client,
):
    # The pinned MLX Audio normalizer rewrites square brackets. These are the user's directions.
    text = prompt.drop_enclosing_quote(prompt.drop_short_pauses(text))
    if not text:
        raise ValueError("input must contain speech or a delivery cue.")
    for marker in prompt.SPECIAL_SURFACE.finditer(text):
        if marker["k"] is not None and not 1 <= int(marker["k"]) <= 16:
            raise ValueError("speaker numbers must be from 1 through 16.")
    check_client()
    voices = model._voices(ref_audio, ref_text)
    start = time.perf_counter()
    sequences, deltas = [], []
    prompt_rows = 0
    for scale, parts, turns in prompts(
        model, text, voices, [instructions] if instructions else [], pauses, reference_cfg, instruction_cfg, tag_cfg
    ):
        check_client()
        state, hidden, count = model._prefill(parts)
        prompt_rows += count
        sequences.append(Sequence(state, hidden, turns))
        deltas.append(scale - 1)
    weights = mx.array(deltas[1:], mx.float32)[:, None, None]
    prefill = time.perf_counter() - start
    decoder = model._load_decoder()
    codec = decoder.stream()
    chunk_size = max(1, round(interval * FRAME_RATE))
    frames, history = [], []
    turns = sequences[0].turns

    def result(audio, final):
        return model._result(audio, decoder, start, prefill, prompt_rows, len(history), True, final)

    for turn, (_, words) in enumerate(turns):
        if turn:
            for sequence in sequences:
                check_client()
                sequence.advance(model, history[-1], turn)
        # Each speaker turn has its own guard against runaway generation.
        budget = min(frame_budget(words), max_frames) if len(turns) > 1 else max_frames
        span = AudioSpan(budget)
        while True:
            check_client()
            scores = guided_logits([model.lm.audio_logits(s.hidden) for s in sequences], weights)
            row = span.sample(
                scores,
                history[-96:],
                mx.random.key(seed + len(history)),
                # MLX Audio skips filtering at top_p == 0. Select the top token instead.
                temperature=0 if top_p == 0 else temperature,
                top_p=top_p,
                top_k=80,
                repetition_penalty=2.4,
            )
            history.append(row)
            done = span.push(row)
            if len(done):
                frames.append(done)
            if sum(map(len, frames)) >= chunk_size:
                audio = codec.decode(np.concatenate(frames))
                frames.clear()
                if len(audio):
                    yield result(audio, False)
                    start = time.perf_counter()
            if span.complete:
                break
            for sequence in sequences:
                check_client()
                sequence.advance(model, row)
        skipped_turn = span.end >= max_frames and turn + 1 < len(turns)
        if span.hit_limit or skipped_turn:
            if not explicit_limit or budget < max_frames:
                raise ValueError("Speech exceeded the model's frame budget. Split the input into shorter passages.")
            report["outcome"] = "duration limit"
            break
        max_frames -= span.end
    codes = np.concatenate(frames) if frames else np.zeros((0, N_CODEBOOKS), np.int32)
    yield result(np.concatenate([codec.decode(codes), codec.flush()]), True)
