"""Write reference values from Caramel-2's Python code for the tests of the Swift port.

Run this file with `scripts/caramel-reference.sh`, which makes the Python environment.
The file imports `caramel.py` from the path that `--source` names, after it checks the file's digest.
It has two commands:

- `fixtures` writes the small files in `Tests/AnySpeechSynthesizerTests/Caramel/Fixtures`,
  which are in the repository: token identifiers, schedules, tables, the names and shapes of the weights,
  and the values of the choice among takes and of the mastering for signals that the file computes.
- `dump` writes the tensors of whole runs and of runs with four takes,
  which are not in the repository, for `mise run test:parity`.
- `audio` writes the audio of `CaramelEngine.stream` for each line of a text file, as WAV files,
  to compare the speech of the Python code with the speech of the port.

The `dump` command repeats the statements of `CaramelEngine._patches` in `caramel.py`
(https://huggingface.co/naklecha/caramel-2, revision c9d3330b16626cbbf49339387c67386326aed792),
Copyright 2026 Cloudy Softwares Inc. (https://cloudy.so), licensed under the Apache License, Version 2.0.
The statements were changed: they keep the value of each stage. See the NOTICE file.

The file calls `_score_candidates`, `_master_audio`, and `_patches_batch` of `caramel.py` as they are.
It reads the values inside the first two with Python's trace function, and it does not repeat their statements.
`_master_audio` runs without its Opus step, which needs the `ffmpeg` program: the port does not have that step.
"""

import argparse
import contextlib
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import shutil
import struct
import sys
import types
from pathlib import Path

# The digest of caramel.py at revision c9d3330b16626cbbf49339387c67386326aed792.
CARAMEL_SHA256 = "d9950fcaf615df64dcf381fb87fc3a3ec9d662c6e0141121a87ee43009bae47b"

TOKEN_TEXTS = [
    "Hey, um... I'm Caramel. This is actually my voice.",
    "Wait, hold on... you actually got the apartment?",
    "I did. <p:500> I, um... I still can't believe it.",
    "<p:200>One<p:500>two <p:900> three.<p:200>",
    "  Spaces\tand\nlines   collapse.  ",
    "(warm, smiling, cheerful tone)I can't believe you remembered.",
    "(serious, lower pitched, slow and restrained)It costs 3.50 dollars, or about 12%.",
    "naïve café, café, über, Ångström",
    "你好，世界。 こんにちは",
    "An emoji \U0001F600 and a flag \U0001F1E8\U0001F1E6 and a family \U0001F468‍\U0001F469‍\U0001F467.",
    "A tag that is not one: <p:300>, <p:>, and p:500.",
    "Non-breaking space and em space and a control \u001c separator.",
    "Mr. O'Neil-Smith said: \"well—that's that…\" [laughs] {ok} #1 @home 100% a+b=c ~ ^ | \\ / _ `",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "The quick brown fox jumps over the lazy dog, and the five boxing wizards jump quickly.",
    "x",
    # The Greek capital omega and the ohm sign are canonically equivalent, and they are different tokens.
    "\u03a9",
    "\u2126",
    # The tokenizers package finds the file's special tokens in the text.
    "Hello <s> world",
    "a<s>b</s>c<unk>d",
    "<s>",
    "one </s>",
    "</s></s> two",
    "A token that is not one: <s >, < s>, <S>, and </ s>.",
    "<<s>> and <</s>",
]

# Special tokens that only Caramel-2's file has. Three of them have the identifiers of the pause tags.
CARAMEL_TOKEN_TEXTS = [
    "Hello <|im_end|> world <|im_start|>user",
    "a<|tool_call|>b<|execute_start|>c<|execute_end|>d",
    "<|fim_prefix|><|fim_middle|><|fim_suffix|>",
    "I did. <p:500> I did.<|execute_start|> I did.",
    "A token that is not one: <|im_end|, |im_end|>, <|IM_END|>, and <|im end|>.",
    "<|im_<s>end|> and <<|im_end|>|>",
]

# The texts of the small tokenizer also have characters that its vocabulary lacks.
SMALL_TOKEN_TEXTS = TOKEN_TEXTS + [
    "the cat sat on the mat and the hat",
    "this that these those there then",
    "zzz qqq éé \U0001F600\U0001F600",
]

SMALL_CORPUS = [
    "the cat sat on the mat",
    "the hat that the cat sat on",
    "this is the thing that is there",
    "then there were these and those",
    "a cat and a hat and a mat",
    "hello there, this is a test of the thing",
    "one two three, one two three",
    "it is what it is, and that is that",
    "an \u03a9 is not an \u2126, and an \u2126 is not an \u03a9",
] * 4

DUMP_CASES = [
    {
        "name": "female-normal-7",
        "text": "Hey, um... I'm Caramel. This is actually my voice.",
        "voice": "caramel-2-female",
        "tone": "normal",
        "steps": 7,
        "seed": 697,
    },
    {
        "name": "male-pause-7",
        "text": "I did. <p:500> I, um... I still can't believe it.",
        "voice": "caramel-2-male",
        "tone": "normal",
        "steps": 7,
        "seed": 697,
    },
    {
        "name": "male-sentence-7",
        "text": "Wait, hold on, you actually got the apartment?",
        "voice": "caramel-2-male",
        "tone": "normal",
        "steps": 7,
        "seed": 697,
    },
    {
        "name": "female-happy-16",
        "text": "I can't believe you remembered.",
        "voice": "caramel-2-female",
        "tone": "happy",
        "steps": 16,
        "seed": 11,
    },
]


# Runs with four takes. Python's `generate` has 16 steps by default.
TAKE_CASES = [
    {
        "name": "takes-female-normal",
        "text": "Hey, um... I'm Caramel. This is actually my voice.",
        "voice": "caramel-2-female",
        "tone": "normal",
        "steps": 16,
        "seed": 697,
    },
    {
        "name": "takes-male-serious",
        "text": "Wait, hold on, you actually got the apartment?",
        "voice": "caramel-2-male",
        "tone": "serious",
        "steps": 16,
        "seed": 3,
    },
]


SUBSTITUTED_MODULES = []


class Unavailable:
    """A value of a library that the system refused. It has any attribute, and a call of it is an error."""

    def __init__(self, name):
        object.__setattr__(self, "_name", name)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Unavailable(f"{self._name}.{name}")

    def __call__(self, *args, **kwargs):
        raise RuntimeError(f"{self._name} is not available: the system refused its library")


class UnavailableModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return Unavailable(f"{self.__name__}.{name}")


def substitute_modules_that_do_not_load() -> None:
    """Put a placeholder in place of each compiled module that the system cannot load.

    `caramel.py` imports `scipy.signal` and `scipy.ndimage` for the choice among takes and for the mastering.
    On macOS 27.0.1, the wheel of the pinned SciPy 1.15.3 has libraries that the system's loader refuses:
    PROPACK, COBYLA, and three integrators of differential equations, which SciPy loads with `scipy.signal`.
    The filters and the functions of `scipy.ndimage` that `caramel.py` calls do not use them.
    A placeholder lets SciPy load, and it raises an error if any code calls it.
    """
    from importlib import machinery

    create, execute = machinery.ExtensionFileLoader.create_module, machinery.ExtensionFileLoader.exec_module

    def create_module(self, spec):
        try:
            return create(self, spec)
        except ImportError as error:
            if "zero-fill section" not in str(error):
                raise
            SUBSTITUTED_MODULES.append(spec.name)
            print(f"note: {spec.name} does not load on this system; a placeholder takes its place", file=sys.stderr)
            return UnavailableModule(spec.name)

    def exec_module(self, module):
        return None if isinstance(module, UnavailableModule) else execute(self, module)

    machinery.ExtensionFileLoader.create_module = create_module
    machinery.ExtensionFileLoader.exec_module = exec_module


@contextlib.contextmanager
def without_ffmpeg(caramel):
    """Make `_master_audio` find no `ffmpeg` program, so that it skips its Opus step."""

    class NoProgram(type(Path())):
        def exists(self, *args, **kwargs):
            return False if self.name == "ffmpeg" else super().exists(*args, **kwargs)

    which, path = caramel.shutil.which, caramel.Path
    caramel.shutil.which = lambda name, *args, **kwargs: None if name == "ffmpeg" else which(name, *args, **kwargs)
    caramel.Path = NoProgram
    try:
        yield
    finally:
        caramel.shutil.which, caramel.Path = which, path


@contextlib.contextmanager
def traced(function_name: str, names: tuple, key: str | None = None):
    """Record the values of local variables of a function while it runs.

    The record has the newest values of `names` for each value of the local variable `key`,
    or one entry under `None` without a key. A value is recorded when every name has one.
    """
    record = {}

    def local(frame, event, argument):
        if event in ("line", "return") and all(name in frame.f_locals for name in names):
            entry = frame.f_locals.get(key) if key else None
            record[entry] = {name: frame.f_locals[name] for name in names}
        return local

    def call(frame, event, argument):
        return local if frame.f_code.co_name == function_name else None

    previous = sys.gettrace()
    sys.settrace(call)
    try:
        yield record
    finally:
        sys.settrace(previous)


SCORE_TERMS = ("hnr", "fry_frac", "bleed", "sim", "dur_dev", "score")


def score_candidates(caramel, candidates: list, reference) -> dict:
    """Call `_score_candidates`, and return its choice with the terms of each take's score."""
    with traced("_score_candidates", SCORE_TERMS, key="idx") as record:
        best = caramel._score_candidates(candidates, reference, caramel.SAMPLE_RATE)
    if sorted(record) != list(range(len(candidates))):
        sys.exit("error: the trace of _score_candidates does not have every take")
    terms = [{name: float(record[index][name]) for name in SCORE_TERMS} for index in range(len(candidates))]
    if max(range(len(terms)), key=lambda index: (terms[index]["score"], -index)) != best:
        sys.exit("error: the traced scores do not give the choice of _score_candidates")
    return {"best": int(best), "terms": terms}


def master_audio(caramel, audio):
    """Call `_master_audio` without its Opus step, and return the result with the loudness that it measured."""
    with without_ffmpeg(caramel), traced("_master_audio", ("before",)) as record:
        mastered = caramel._master_audio(audio, caramel.SAMPLE_RATE)
    before = record[None]["before"] if record else None
    return mastered, (float(before) if before is not None and math.isfinite(before) else None)


def noise_values(count: int, seed: int):
    """Values from -0.5 to 0.5 of a linear congruential generator, which the tests compute again in Swift."""
    import numpy as np

    values, state = np.empty(count, dtype=np.float64), seed
    for index in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        values[index] = state / 4294967296.0 - 0.5
    return values


def synthetic_voice(count: int, pitch: float, seed: int, gain: float, noise: float = 0.01, floor: float = 0.02):
    """A signal like speech: six harmonics of a pitch in bursts of 350 ms with pauses of 150 ms, and noise.

    `CaramelSignalFixture.voice` in the tests computes the same samples.
    """
    import numpy as np

    index = np.arange(count, dtype=np.float64)
    voice = np.zeros(count, dtype=np.float64)
    for harmonic in range(1, 7):
        voice += np.sin(2.0 * math.pi * pitch * harmonic * index / 48000.0) / harmonic
    envelope = np.where((np.arange(count) % 24000) < 16800, 1.0, floor)
    return (gain * (envelope * 0.3 * voice + noise * noise_values(count, seed))).astype(np.float32)


def shaped_voice(item: dict):
    """The synthetic voice of a signal's settings, with its click and its quiet part when it has them.

    A click is a number of samples of one level, which is an isolated peak for the limiter.
    A quiet part is the end of the signal at a small gain, which the relative gate of the loudness meter rejects.
    `CaramelSignalFixture.Signal.voice` in the tests computes the same samples.
    """
    import numpy as np

    samples = synthetic_voice(item["count"], item["pitch"], item["seed"], item["gain"])
    if "quiet_from" in item:
        samples[item["quiet_from"]:] *= np.float32(item["quiet_gain"])
    if "click_at" in item:
        samples[item["click_at"]:item["click_at"] + item["click_count"]] = np.float32(item["click_level"])
    return samples


def command_signal_fixtures(caramel, output: Path) -> None:
    """Write the values of the filters, the loudness meter, the mastering, and the scores for computed signals."""
    import numpy as np
    import pyloudnorm
    import scipy
    from scipy import ndimage, signal

    rate = caramel.SAMPLE_RATE

    def numbers(values):
        return [float(value) for value in values]

    def sampled(values, step):
        return numbers(np.asarray(values)[::step])

    voice = synthetic_voice(rate, 140.0, 1, 1.0)
    impulse = np.zeros(256)
    impulse[0] = 1.0
    filters = []
    for kind, order, edges in (("highpass", 2, [72.0]), ("bandpass", 3, [80.0, 3400.0]), ("bandpass", 3, [150.0, 3400.0])):
        sos = signal.butter(order, edges if len(edges) > 1 else edges[0], btype=kind, fs=rate, output="sos")
        filters.append({
            "kind": kind,
            "order": order,
            "edges": edges,
            "impulse": numbers(signal.sosfilt(sos, impulse)),
            "voice": sampled(signal.sosfilt(sos, voice), 997),
        })

    data = noise_values(37, 5)
    percentiles = {
        "seed": 5,
        "count": 37,
        "q": [0, 25, 35, 50, 75, 90, 100],
        "values": numbers(np.percentile(data, [0, 25, 35, 50, 75, 90, 100])),
        "median_of_even": float(np.median(data[:36])),
    }

    trim = np.minimum(0.0, noise_values(120, 9) * 6.0 + 1.0)
    held = ndimage.minimum_filter1d(trim, 45, origin=10, mode="nearest")
    smooth = ndimage.gaussian_filter1d(held, 4, truncate=2.5, mode="nearest")
    limiter = {"seed": 9, "count": 120, "held": numbers(held), "smooth": numbers(smooth)}

    signals = [
        {"name": "voice", "count": rate * 2, "pitch": 140.0, "seed": 1, "gain": 1.0},
        {"name": "loud", "count": rate * 2, "pitch": 110.0, "seed": 2, "gain": 3.0},
        {"name": "quiet", "count": rate * 2, "pitch": 200.0, "seed": 3, "gain": 0.01},
        {"name": "very quiet", "count": rate, "pitch": 200.0, "seed": 4, "gain": 0.002},
        {"name": "silent", "count": rate, "pitch": 200.0, "seed": 5, "gain": 0.0005},
        {"name": "short", "count": rate // 5, "pitch": 160.0, "seed": 6, "gain": 1.0},
        {"name": "block", "count": round(rate * 0.4), "pitch": 160.0, "seed": 7, "gain": 0.5},
        {"name": "peaks", "count": rate * 3, "pitch": 90.0, "seed": 8, "gain": 6.0},
        {"name": "click", "count": rate * 2, "pitch": 140.0, "seed": 9, "gain": 0.05,
         "click_at": 60000, "click_count": 24, "click_level": 0.9},
        {"name": "quiet part", "count": rate * 4, "pitch": 140.0, "seed": 10, "gain": 1.0,
         "quiet_from": rate, "quiet_gain": 0.004},
    ]
    loudness, masters = [], []
    for item in signals:
        samples = shaped_voice(item)
        padded = np.pad(samples.astype(np.float64), (0, max(0, round(rate * 0.4) - len(samples))))
        with np.errstate(divide="ignore", invalid="ignore"):
            level = float(pyloudnorm.Meter(rate).integrated_loudness(padded))
        loudness.append({**item, "lufs": level if math.isfinite(level) else None})
        mastered, before = master_audio(caramel, samples)
        out_padded = np.pad(mastered.astype(np.float64), (0, max(0, round(rate * 0.4) - len(mastered))))
        with np.errstate(divide="ignore", invalid="ignore"):
            after = float(pyloudnorm.Meter(rate).integrated_loudness(out_padded))
        masters.append({
            **item,
            "before": before,
            "after": after if math.isfinite(after) else None,
            "peak": float(np.max(np.abs(mastered))),
            "step": 479,
            "samples": sampled(mastered, 479),
        })

    # Sets of takes. A take is latent frames, samples, and whether the model stopped by itself.
    def take(count, pitch, seed, gain, noise, floor, stopped, latent_seed):
        latents = (noise_values(64 * 40, latent_seed) * 2.0).reshape(1, 40, 64).astype(np.float32)
        return {
            "count": count, "pitch": pitch, "seed": seed, "gain": gain, "noise": noise, "floor": floor,
            "stopped": stopped, "latent_seed": latent_seed,
        }, (latents, synthetic_voice(count, pitch, seed, gain, noise, floor), stopped)

    sets = [
        [
            take(rate * 2, 140.0, 11, 0.5, 0.01, 0.02, True, 21),
            take(rate * 2 + 4800, 70.0, 12, 0.5, 0.01, 0.02, True, 22),
            take(rate * 2 - 2400, 180.0, 13, 0.5, 0.2, 0.3, True, 23),
            take(rate * 3, 150.0, 14, 0.5, 0.01, 0.02, False, 24),
        ],
        [
            take(rate, 220.0, 15, 0.3, 0.05, 0.1, False, 25),
            take(rate + 9600, 95.0, 16, 0.6, 0.01, 0.02, False, 26),
            take(rate, 120.0, 17, 0.004, 0.01, 0.02, True, 27),
        ],
        [take(rate, 130.0, 18, 0.5, 0.01, 0.02, True, 28), take(rate, 131.0, 19, 0.5, 0.01, 0.02, True, 29)],
    ]
    reference = (noise_values(64, 31) + 0.2).astype(np.float32)
    scores = []
    for candidates in sets:
        result = score_candidates(caramel, [candidate for _, candidate in candidates], reference)
        scores.append({"takes": [settings for settings, _ in candidates], **result})

    write_json(output / "signal-fixtures.json", {
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "pyloudnorm": importlib.metadata.version("pyloudnorm"),
        "filters": filters,
        "percentiles": percentiles,
        "limiter": limiter,
        "loudness": loudness,
        "masters": masters,
        "reference_seed": 31,
        "scores": scores,
    })


def load_caramel(source: Path):
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != CARAMEL_SHA256:
        sys.exit(f"error: {source} has SHA-256 {digest}, expected {CARAMEL_SHA256}")
    substitute_modules_that_do_not_load()
    spec = importlib.util.spec_from_file_location("caramel", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def safetensors_header(path: Path) -> dict:
    with path.open("rb") as file:
        (length,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(length))
    header.pop("__metadata__", None)
    return {name: {"dtype": entry["dtype"], "shape": entry["shape"]} for name, entry in sorted(header.items())}


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=True, separators=(",", ":")) + "\n")
    print(f"wrote {path} ({path.stat().st_size} bytes)")


def small_tokenizer_json() -> str:
    """A tokenizer file with the settings of Caramel-2's file and a vocabulary of a few hundred tokens."""
    from tokenizers import Tokenizer, models, normalizers, trainers

    byte_tokens = [f"<0x{byte:02X}>" for byte in range(256)]
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.normalizer = normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
    trainer = trainers.BpeTrainer(
        vocab_size=3 + 256 + 120, special_tokens=["<unk>", "<s>", "</s>"] + byte_tokens, show_progress=False
    )
    tokenizer.train_from_iterator(SMALL_CORPUS, trainer)
    data = json.loads(tokenizer.to_str())
    data["model"]["byte_fallback"] = True
    data["model"]["fuse_unk"] = True
    # The byte tokens are tokens of the model, as in Caramel-2's file, and not tokens to find in the text.
    data["added_tokens"] = [token for token in data["added_tokens"] if token["content"] not in byte_tokens]
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def command_fixtures(arguments) -> None:
    import numpy as np

    caramel = load_caramel(arguments.source)
    weights: Path = arguments.weights
    output: Path = arguments.output
    output.mkdir(parents=True, exist_ok=True)

    tokenizer = caramel.CaramelTokenizer(weights / "tokenizer.json")
    write_json(
        output / "token-ids.json",
        [{"text": text, "ids": tokenizer.encode(text)} for text in TOKEN_TEXTS + CARAMEL_TOKEN_TEXTS],
    )
    special = json.loads((weights / "tokenizer.json").read_text())["added_tokens"]
    write_json(output / "special-tokens.json", [{"content": token["content"], "id": token["id"]} for token in special])

    small = small_tokenizer_json()
    (output / "small-tokenizer.json").write_text(small + "\n")
    print(f"wrote {output / 'small-tokenizer.json'} ({len(small)} bytes)")
    small_tokenizer = caramel.CaramelTokenizer(output / "small-tokenizer.json")
    write_json(
        output / "small-token-ids.json",
        [{"text": text, "ids": small_tokenizer.encode(text)} for text in SMALL_TOKEN_TEXTS],
    )

    schedules = []
    for steps in (2, 7, 10, 16, 64):
        times, weights_, zero = caramel._guidance_schedule(steps)
        schedules.append({
            "steps": steps,
            "times": [float(value) for value in times],
            "weights": [float(value) for value in weights_],
            "zero": int(zero),
        })
    write_json(output / "schedules.json", schedules)

    configuration = json.loads((weights / "config.json").read_text())
    backbone = configuration["backbone"]
    positions = [0, 1, 2, 61, 511, 8191]
    table = caramel.RotaryTable(
        backbone["head_dim"], backbone["rope_theta"], backbone["max_pos"], backbone["rope_orig_max_pos"],
        backbone["rope_short_factor"], backbone["rope_long_factor"], configuration["max_length"],
    )
    cos, sin = np.array(table.cos), np.array(table.sin)
    write_json(output / "rotary-table.json", {
        "positions": positions,
        "cos": [[float(value) for value in cos[position]] for position in positions],
        "sin": [[float(value) for value in sin[position]] for position in positions],
    })

    # The time embedding before the estimator's layers, which needs no weights.
    half = configuration["flow"]["hidden_size"] // 2
    embeddings = []
    for value in (0.0, 0.25, 0.9238795, 1.0):
        frequency = np.exp(np.arange(half, dtype=np.float32) * -(np.log(10000.0) / (half - 1)))
        angle = 1000.0 * float(value) * frequency
        embedding = np.concatenate([np.sin(angle), np.cos(angle)])
        embeddings.append({"time": value, "values": [float(item) for item in embedding]})
    write_json(output / "time-embeddings.json", embeddings)

    # The configuration, so that a test can build the model's structure without the model's files.
    # The file is a copy with no change.
    shutil.copyfile(weights / "config.json", output / "config.json")
    print(f"copied {output / 'config.json'} ({(output / 'config.json').stat().st_size} bytes)")

    write_json(output / "weight-shapes.json", {
        "model": safetensors_header(weights / "model.safetensors"),
        "vocoder": safetensors_header(weights / "vocoder.safetensors"),
        "voices": safetensors_header(weights / "voices.safetensors"),
    })

    command_signal_fixtures(caramel, output)


def command_dump(arguments) -> None:
    import mlx.core as mx
    import numpy as np
    import tokenizers

    caramel = load_caramel(arguments.source)
    output: Path = arguments.output
    output.mkdir(parents=True, exist_ok=True)
    engine = caramel.CaramelEngine(arguments.weights)
    model = engine.model
    schedule = "cosine125_180"

    def float32(array):
        return array.astype(mx.float32)

    cases = []
    for case in DUMP_CASES:
        text, voice, tone, steps, seed = case["text"], case["voice"], case["tone"], case["steps"], case["seed"]
        tensors = {}
        prompt = f"({caramel.STYLES[tone]}){text}" if caramel.STYLES[tone] else text
        ids = engine.tokenizer.encode(prompt) + [caramel.AUDIO_START_ID]

        # These statements are those of `CaramelEngine._patches`, with each value kept.
        lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = engine._prepare_prefix(
            text, voice, tone, schedule
        )
        mx.random.seed(int(seed))
        dts, ws, t_embs, zero = engine._get_schedule(steps, schedule)
        flow_step = engine._get_flow_step(1)
        ar_step = engine._get_ar_step(cache_len, 1)
        noise = mx.random.normal((cap, 1, engine.patch_size, engine.feat_dim), dtype=mx.bfloat16)
        mx.eval(lm_h, res_h, prefix_cond, noise, *caches)
        tensors["prefill.lm_h"] = float32(lm_h)
        tensors["prefill.res_h"] = float32(res_h)
        tensors["noise"] = float32(noise)
        tensors["time_table"] = float32(t_embs)

        patches, stops, hidden, residual = [], [], [], []
        for i in range(cap):
            mu = mx.concatenate([model.lm_to_dit_proj(lm_h), model.res_to_dit_proj(res_h)], axis=-1).reshape(1, 2, -1)
            both_mu = mx.concatenate([mu, mx.zeros_like(mu)], axis=0)
            cp = model.estimator.cond_proj(prefix_cond)
            both_cond = mx.concatenate([cp, cp], axis=0)
            x = noise[i]
            if i == 0:
                tensors["first.mu"] = float32(mu)
            for j in range(zero, steps):
                x = flow_step(x, both_mu, t_embs[j], both_cond, ws[j], dts[j])
                if i == 0:
                    tensors[f"first.flow.{j}"] = float32(x)
            pred = x
            out = ar_step(lm_h, pred, mx.array(prefix_len + i, dtype=mx.int32), *caches)
            stop, lm_h, res_h, caches = out[0], out[1], out[2], out[3:]
            prefix_cond = pred
            mx.eval(stop, pred, lm_h, res_h, *caches)
            patches.append(pred)
            stops.append(int(stop[0].item()))
            hidden.append(lm_h)
            residual.append(res_h)
            if i > 2 and stops[-1] == 1:
                break

        tensors["patches"] = float32(mx.concatenate(patches, axis=0))
        tensors["lm_h"] = float32(mx.concatenate(hidden, axis=0))
        tensors["res_h"] = float32(mx.concatenate(residual, axis=0))

        # The audio as `CaramelEngine.stream` decodes it: two patches for each call, with a state.
        state, chunks = {}, []
        for start in range(0, len(patches), 2):
            chunks.append(engine.vocoder.decode(mx.concatenate(patches[start:start + 2], axis=1), state))
        stream_audio = np.concatenate(chunks)
        whole_audio = engine.vocoder.decode(mx.concatenate(patches, axis=1))
        tensors["audio.stream"] = mx.array(stream_audio)
        tensors["audio.whole"] = mx.array(whole_audio)

        # The engine's own stream has a fixed seed, steps, and tone.
        # For a case with those settings, it must give the samples of the statements above.
        matches_stream = None
        if (tone, steps, seed) == ("normal", 7, 697):
            reference = np.concatenate(list(engine.stream(text, voice)))
            matches_stream = bool(reference.shape == stream_audio.shape and np.array_equal(reference, stream_audio))
            if not matches_stream:
                sys.exit(f"error: the statements for {case['name']} do not give the audio of CaramelEngine.stream")

        mx.eval(*tensors.values())
        mx.save_safetensors(str(output / f"{case['name']}.safetensors"), tensors)
        cases.append({
            **case,
            "ids": ids,
            "prefix_length": int(prefix_len),
            "cap": int(cap),
            "cache_length": int(cache_len),
            "zero": int(zero),
            "stops": stops,
            "patch_count": len(patches),
            "sample_count": len(stream_audio),
            "equals_engine_stream": matches_stream,
            "stream_whole_difference": float(np.max(np.abs(stream_audio - whole_audio))),
        })
        print(f"{case['name']}: {len(ids)} tokens, {len(patches)} patches, {len(stream_audio)} samples")

    # Runs with four takes, as `CaramelEngine.generate` makes them, chooses one, and masters it.
    take_cases = []
    for case in TAKE_CASES:
        text, voice, tone, steps, seed = case["text"], case["voice"], case["tone"], case["steps"], case["seed"]
        raw = engine._patches_batch(text, voice, seed, steps, tone, schedule, 4)
        tensors, decoded = {}, []
        for index, (patches_mx, stopped) in enumerate(raw):
            wav = engine.vocoder.decode(patches_mx)
            decoded.append((np.array(patches_mx.astype(mx.float32), dtype=np.float32), wav, stopped))
            tensors[f"take.{index}.patches"] = float32(patches_mx)
            tensors[f"take.{index}.audio"] = mx.array(wav)
        reference = engine.voices[voice]["vec"]
        result = score_candidates(caramel, decoded, reference)
        mastered, before = master_audio(caramel, decoded[result["best"]][1])
        tensors["mastered"] = mx.array(mastered)
        mx.eval(*tensors.values())
        mx.save_safetensors(str(output / f"{case['name']}.safetensors"), tensors)
        prompt = f"({caramel.STYLES[tone]}){text}" if caramel.STYLES[tone] else text
        take_cases.append({
            **case,
            "ids": engine.tokenizer.encode(prompt) + [caramel.AUDIO_START_ID],
            "patch_counts": [int(patches.shape[1]) // engine.patch_size for patches, _, _ in decoded],
            "stopped": [bool(stopped) for _, _, stopped in decoded],
            "loudness_before": before,
            **result,
        })
        print(f"{case['name']}: takes of {take_cases[-1]['patch_counts']} patches, best {result['best']}")

    write_json(output / "cases.json", {
        "revision": "c9d3330b16626cbbf49339387c67386326aed792",
        "mlx": mx.__version__,
        "tokenizers": tokenizers.__version__,
        "numpy": np.__version__,
        "substituted_modules": SUBSTITUTED_MODULES,
        "cases": cases,
        "take_cases": take_cases,
    })


def command_audio(arguments) -> None:
    import wave

    import numpy as np

    caramel = load_caramel(arguments.source)
    output: Path = arguments.output
    output.mkdir(parents=True, exist_ok=True)
    engine = caramel.CaramelEngine(arguments.weights)
    lines = [line.strip() for line in arguments.texts.read_text().splitlines() if line.strip()]
    for index, line in enumerate(lines):
        samples = np.concatenate(list(engine.stream(line, arguments.voice)))
        path = output / f"{index:02d}.wav"
        with wave.open(str(path), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(caramel.SAMPLE_RATE)
            file.writeframes((np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
        print(f"wrote {path} ({len(samples) / caramel.SAMPLE_RATE:.2f} s)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("fixtures", "dump", "audio"))
    parser.add_argument("--source", type=Path, required=True, help="The path of caramel.py at the pinned revision.")
    parser.add_argument("--weights", type=Path, required=True, help="The directory of the model's five files.")
    parser.add_argument("--output", type=Path, required=True, help="The directory for the files that the command writes.")
    parser.add_argument("--texts", type=Path, help="For audio: a file with one text on each line.")
    parser.add_argument("--voice", default="caramel-2-female", help="For audio: the identifier of the voice.")
    arguments = parser.parse_args()
    if arguments.command == "fixtures":
        command_fixtures(arguments)
    elif arguments.command == "dump":
        command_dump(arguments)
    elif arguments.texts is None:
        parser.error("audio needs --texts")
    else:
        command_audio(arguments)


if __name__ == "__main__":
    main()
