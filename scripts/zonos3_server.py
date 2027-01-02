# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "mlx==0.33.0",
#   "mlx-audio @ git+https://github.com/Neywa-Labs/mlx-audio@aa7e5db8f4955253d0fe167ee0089e90db2f29c2",
#   "numpy>=2",
#   "tokenizers==0.23.3",
# ]
# ///
"""Serve ZONOS3-Small (3-bit MLX) on this Mac, with the experts on disk.

    uv run scripts/zonos3_server.py --weights DIRECTORY [--port 8093] [--slots 32]

DIRECTORY has the files of https://huggingface.co/Jamshoot/ZONOS3-Small-3bit-MLX
at revision 93e97524afd452c75a4817fa8ab03fd4c6843348. The script downloads no weights.

The model's 12,032 experts use 24.1 GiB, which does not fit beside the other weights on a 36 GB Mac.
Each step uses 8 of the 256 experts of each layer, so the script keeps `--slots` experts of each layer in memory
and reads the others from the checkpoint when the model asks for them.
The loader adapts LatentMoE from MLX Audio (https://github.com/Neywa-Labs/mlx-audio)
to read selected experts on demand. zonos3_generation.py adds guidance for voices,
instructions and delivery cues from https://github.com/Zyphra/ZONOS3-Small.
See LICENSE and NOTICE for terms and attribution.

The server listens on 127.0.0.1 and makes one utterance at a time.
GET /health checks readiness. GET /v1/models lists the available voices.
POST /v1/audio/speech takes a JSON object with input and response_format ("framed_pcm").
The response streams records of little-endian mono PCM16 at X-Sample-Rate.
Each starts with its byte count as a little-endian UInt32. Zero marks success.
A disconnect before that marker means the synthesis did not finish.

A voice is `none`, which lets the model choose or follow the instructions,
or the name of a recording from `--add-voice NAME=FILE`. Use only recordings that you have permission to use.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import select
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, wait
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_audio.tts.models.zonos3_small import Model, ModelConfig
from mlx_audio.tts.models.zonos3_small.config import FRAME_RATE, SAMPLE_RATE, LMConfig
from mlx_audio.tts.models.zonos3_small.generation import frame_budget
from mlx_audio.tts.models.zonos3_small.lm import LatentMoE
from zonos3_generation import generate

MODEL_ID = "ZONOS3-Small-3bit-MLX"
BITS, GROUP_SIZE = 3, 64
SIDES = ("experts_in", "experts_out")
PARTS = ("weight", "scales", "biases")


# ---------------------------------------------------------------------- experts on disk


class Checkpoint:
    """Tensor offsets in the checkpoint shards, kept open for the life of the server."""

    def __init__(self, root: Path):
        self.root = root
        names = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.files: dict[str, int] = {}
        self.entries: dict[str, tuple[int, int, int, list[int], str]] = {}
        for file in sorted(set(names.values())):
            if Path(file).name != file or not file.endswith(".safetensors"):
                raise ValueError(f"invalid shard name: {file}")
            fd = os.open(root / file, os.O_RDONLY)
            self.files[file] = fd
            (length,) = struct.unpack("<Q", os.pread(fd, 8, 0))
            if length > 100_000_000:
                raise ValueError(f"invalid safetensors header in {file}")
            header = json.loads(os.pread(fd, length, 8))
            file_size = os.fstat(fd).st_size
            header.pop("__metadata__", None)
            for name, entry in header.items():
                start, end = entry["data_offsets"]
                if names.get(name) != file or not 0 <= start <= end <= file_size - 8 - length:
                    raise ValueError(f"invalid tensor {name} in {file}")
                self.entries[name] = (fd, 8 + length + start, end - start, entry["shape"], entry["dtype"])

    def dense_weights(self) -> list[tuple[str, mx.array]]:
        """Every tensor but the experts. MLX reads each from disk at its first use."""
        out = []
        for file in self.files:
            tensors = mx.load(str(self.root / file))
            if not isinstance(tensors, dict):
                raise TypeError(f"expected a safetensors shard: {file}")
            out.extend((k, v) for k, v in tensors.items() if ".experts_" not in k)
        return out


class Statistics:
    def __init__(self):
        self.reset()

    def reset(self):
        self.hits = self.misses = self.bytes = 0
        self.read_seconds = 0.0

    def summary(self) -> dict:
        total = self.hits + self.misses
        return {
            "expert_hit_rate": round(self.hits / total, 4) if total else None,
            "expert_reads": self.misses,
            "gigabytes_read": round(self.bytes / 1e9, 2),
            "read_seconds": round(self.read_seconds, 2),
        }


class ExpertCache:
    """The experts of one layer that are in memory, in a fixed number of slots.

    A miss reads the expert from disk directly into the MLX buffer of the slot whose use is the oldest.
    The GPU never reads a slot during a write: a caller evaluates the routes of a layer first,
    which needs every earlier result of the model, and so every earlier use of the layer's slots.
    """

    def __init__(
        self,
        checkpoint: Checkpoint,
        layer: int,
        config: LMConfig,
        slots: int,
        readers: ThreadPoolExecutor,
        stats: Statistics,
    ):
        self.slots, self.readers, self.stats = slots, readers, stats
        self.arrays: dict[str, dict[str, mx.array]] = {}
        self.targets: list[tuple[int, int, int, memoryview]] = []
        experts = config.moe_n_experts
        shapes = {
            "experts_in": (2 * config.expert_hidden, config.routed_dim),
            "experts_out": (config.routed_dim, config.expert_hidden),
        }
        for side, (rows, cols) in shapes.items():
            self.arrays[side] = {}
            for part in PARTS:
                fd, offset, size, shape, dtype = checkpoint.entries[f"lm.layers.{layer}.ffn.{side}.{part}"]
                width = cols * BITS // 32 if part == "weight" else cols // GROUP_SIZE
                expected = "U32" if part == "weight" else "BF16"
                if (
                    dtype != expected
                    or shape != [experts, rows, width]
                    or size != math.prod(shape) * (4 if dtype == "U32" else 2)
                ):
                    raise ValueError(f"unexpected tensor layout for {side}.{part} in layer {layer}")
                storage = mx.zeros((slots, *shape[1:]), mx.uint32 if dtype == "U32" else mx.uint16)
                values = storage if dtype == "U32" else storage.view(mx.bfloat16)
                mx.eval(storage, values)
                self.arrays[side][part] = values
                # The view keeps the MLX buffer alive, and a write to it is a write to the array.
                view = memoryview(np.array(storage, copy=False)).cast("B")
                self.targets.append((fd, offset, size // experts, view))
            scale = f"lm.layers.{layer}.ffn.{side}.global_scale"
            if scale in checkpoint.entries:
                fd, offset, size, shape, dtype = checkpoint.entries[scale]
                if dtype != "F32" or shape != [experts] or size != 4 * experts:
                    raise ValueError(f"unexpected tensor layout for {scale}")
                if not (np.frombuffer(os.pread(fd, size, offset), np.float32) == 1).all():
                    raise ValueError("expert multipliers other than 1 are not supported")
        self.slot_of = np.full(experts, -1, np.int64)
        self.expert_in = np.full(slots, -1, np.int64)
        self.used = np.zeros(slots, np.int64)
        self.clock = 0

    def _read(self, expert: int, slot: int) -> int:
        total = 0
        for fd, offset, size, view in self.targets:
            target = view[slot * size : (slot + 1) * size]
            done = 0
            while done < size:
                count = os.preadv(fd, [target[done:]], offset + expert * size + done)
                if count <= 0:
                    raise OSError("the checkpoint ended before the expert did")
                done += count
            total += size
        return total

    def load(self, experts: np.ndarray) -> np.ndarray:
        """The slots of distinct experts, at most one for each slot, after the missing ones are read."""
        self.clock += 1
        slots = self.slot_of[experts]
        missing = slots < 0
        self.used[slots[~missing]] = self.clock
        count = int(missing.sum())
        self.stats.hits += len(experts) - count
        if count:
            start = time.perf_counter()
            free = np.argsort(self.used, kind="stable")[:count]
            wanted = experts[missing]
            evicted = self.expert_in[free]
            self.slot_of[evicted[evicted >= 0]] = -1
            # If a read fails, invalidate every affected slot. Wait for all writes
            # to finish before a subsequent request can reuse the buffers.
            self.expert_in[free] = -1
            futures = [self.readers.submit(self._read, int(expert), int(slot)) for expert, slot in zip(wanted, free)]
            wait(futures)
            self.stats.bytes += sum(f.result() for f in futures)
            self.slot_of[wanted] = free
            self.expert_in[free] = wanted
            self.used[free] = self.clock
            slots[missing] = free
            self.stats.misses += count
            self.stats.read_seconds += time.perf_counter() - start
        return slots


class PagedLatentMoE(LatentMoE):
    """MLX Audio's mixture of experts, with its experts from an ``ExpertCache``."""

    def __init__(self, config, cache: ExpertCache):
        super().__init__(config, "bf16")
        for side in SIDES:  # placeholders that MLX has not allocated
            self.pop(side)
        self._cache = cache

    def _multiply(self, side: str, x: mx.array, slots: mx.array, is_sorted: bool) -> mx.array:
        a = self._cache.arrays[side]
        return mx.gather_qmm(
            x, a["weight"], a["scales"], a["biases"],
            rhs_indices=slots, transpose=True, group_size=GROUP_SIZE, bits=BITS, sorted_indices=is_sorted,
        )  # fmt: skip

    def _experts(self, latent: mx.array, slots: np.ndarray, is_sorted: bool) -> mx.array:
        index = mx.array(slots.astype(np.uint32))
        h = self._multiply("experts_in", latent, index, is_sorted)
        h = h[..., 0::2] * nn.silu(h[..., 1::2])
        return self._multiply("experts_out", h, index, is_sorted)[:, 0]

    def __call__(self, x: mx.array) -> mx.array:
        # The statements before and after the experts repeat LatentMoE.__call__.
        c, n, topk = self.c, x.shape[0], self.c.moe_router_topk
        raw = self.in_proj(x).astype(mx.float32)
        rstd = mx.rsqrt(mx.square(x.astype(mx.float32)).mean(-1, keepdims=True) + c.norm_eps)
        logits = raw[:, c.routed_dim :] * rstd
        ids = mx.argpartition(self.router_bias - logits, kth=topk - 1, axis=-1)[:, :topk]
        weights = mx.softmax(mx.take_along_axis(logits, ids, axis=-1), axis=-1)
        latent = raw[:, : c.routed_dim]
        mx.eval(ids, latent, weights)
        routes = np.array(ids).reshape(-1)
        rows = np.repeat(np.arange(n), topk)

        experts, position = np.unique(routes, return_inverse=True)
        if n == 1:
            y = self._experts(
                mx.broadcast_to(latent[:, None], (topk, 1, c.routed_dim)), self._cache.load(experts)[position], False
            )
        else:
            # A long prompt can use more experts than there are slots, so the experts run in groups.
            pieces, order = [], []
            for first in range(0, len(experts), self._cache.slots):
                group = experts[first : first + self._cache.slots]
                slots = self._cache.load(group)
                chosen = np.flatnonzero((position >= first) & (position < first + len(group)))
                route_slots = slots[position[chosen] - first]
                by_slot = np.argsort(route_slots, kind="stable")
                chosen = chosen[by_slot]
                piece = self._experts(latent[mx.array(rows[chosen])][:, None], route_slots[by_slot], True)
                mx.eval(piece)  # before the next group takes the slots
                pieces.append(piece)
                order.append(chosen)
            y = mx.concatenate(pieces)[mx.array(np.argsort(np.concatenate(order)))]
        y = (y.reshape(n, topk, -1) * weights[..., None]).sum(axis=1)
        return self.out_proj(y.astype(x.dtype))


def load_model(root: Path, slots: int) -> tuple[Model, Statistics]:
    config = json.loads((root / "config.json").read_text())
    if (config["experts"], config["group_size"]) != ("affine3", GROUP_SIZE):
        raise ValueError("expected the 3-bit affine weights with a group size of 64")
    config.update(experts="bf16", model_path=str(root))
    model = Model(ModelConfig.from_dict(config))
    checkpoint, stats = Checkpoint(root), Statistics()
    readers = ThreadPoolExecutor(8, "experts")
    if slots < model.lm.c.moe_router_topk:
        raise ValueError("the number of slots must be at least the number of experts of one step")
    for i, layer in enumerate(model.lm.layers):
        if isinstance(layer.ffn, LatentMoE):
            layer.ffn = PagedLatentMoE(model.lm.c, ExpertCache(checkpoint, i, model.lm.c, slots, readers, stats))
    model.load_weights(checkpoint.dense_weights(), strict=True)
    # The encoders of a recorded voice stay on disk until a request has one.
    mx.eval(model.lm.parameters())
    model.eval()
    model = Model.post_load_hook(model, root)
    decoder = model._load_decoder()
    mx.eval(decoder.P.parameters())
    mx.clear_cache()
    return model, stats


# ---------------------------------------------------------------------- memory guard


class _Usage(ctypes.Structure):
    """`struct rusage_info_v4` of <sys/resource.h>."""

    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in [
            "user_time",
            "system_time",
            "pkg_idle_wkups",
            "interrupt_wkups",
            "pageins",
            "wired_size",
            "resident_size",
            "phys_footprint",
            "proc_start_abstime",
            "proc_exit_abstime",
            "child_user_time",
            "child_system_time",
            "child_pkg_idle_wkups",
            "child_interrupt_wkups",
            "child_pageins",
            "child_elapsed_abstime",
            "diskio_bytesread",
            "diskio_byteswritten",
            "cpu_time_qos_default",
            "cpu_time_qos_maintenance",
            "cpu_time_qos_background",
            "cpu_time_qos_utility",
            "cpu_time_qos_legacy",
            "cpu_time_qos_user_initiated",
            "cpu_time_qos_user_interactive",
            "billed_system_time",
            "serviced_system_time",
            "logical_writes",
            "lifetime_max_phys_footprint",
            "instructions",
            "cycles",
            "billed_energy",
            "serviced_energy",
            "interval_max_phys_footprint",
            "runnable_time",
        ]
    ]


_libproc = ctypes.CDLL("/usr/lib/libproc.dylib")


def footprint() -> tuple[int, int]:
    """The physical footprint of this process, and its maximum, in bytes."""
    usage = _Usage()
    if _libproc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(usage)):
        return 0, 0
    return usage.phys_footprint, usage.lifetime_max_phys_footprint


def host_memory() -> tuple[int, float]:
    """The system's memory pressure level (1 normal, 2 warning, 4 critical) and its swap use in MB."""
    text = subprocess.run(
        ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level", "vm.swapusage"],
        capture_output=True, text=True, check=True, env={"LC_ALL": "C"}, timeout=5,
    ).stdout.splitlines()  # fmt: skip
    return int(text[0]), float(text[1].split("used = ")[1].split("M")[0])


def guard_memory(limit_mb: float, log: Path | None) -> None:
    """Stop on critical memory pressure or excessive system swap growth."""
    _, start = host_memory()
    began = time.time()
    file = log.open("w", buffering=1) if log else None
    if file:
        file.write("seconds,footprint_gib,mlx_active_gib,mlx_cache_gib,pressure_level,swap_mb\n")

    def watch():
        while True:
            try:
                check()
            except (OSError, ValueError, IndexError, subprocess.SubprocessError) as error:
                print(f"stopped: memory monitor failed: {error}", file=sys.stderr, flush=True)
                os._exit(3)
            time.sleep(0.5)

    def check():
        level, swap = host_memory()
        if file:
            sizes = (footprint()[0], mx.get_active_memory(), mx.get_cache_memory())
            values = ",".join(f"{s / 2**30:.3f}" for s in sizes)
            file.write(f"{time.time() - began:.1f},{values},{level},{swap:.0f}\n")
        if level >= 4 or swap - start > limit_mb:
            print(f"stopped: pressure level {level}, swap grew by {swap - start:.0f} MB", file=sys.stderr, flush=True)
            os._exit(3)

    threading.Thread(target=watch, daemon=True).start()


# ---------------------------------------------------------------------- server


class ClientLeft(Exception):
    """The client closed its connection."""


def arguments(body: dict) -> dict:
    """Validate all request options before loading a recording or starting a stream."""
    known = {
        "input",
        "model",
        "voice",
        "instructions",
        "seed",
        "temperature",
        "max_seconds",
        "response_format",
        "reference_cfg",
        "instruction_cfg",
        "tag_cfg",
        "top_p",
        "pauses",
    }
    if not isinstance(body, dict):
        raise TypeError("Expected a JSON object.")
    if unknown := set(body) - known:
        raise ValueError(f"Unsupported members: {', '.join(sorted(unknown))}.")
    text = body.get("input")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("input must contain text.")
    if body.get("response_format") != "framed_pcm":
        raise ValueError("response_format must be framed_pcm.")
    if body.get("model", MODEL_ID) != MODEL_ID:
        raise ValueError(f"model must be {MODEL_ID}.")
    voice = body.get("voice", "none")
    if not isinstance(voice, str):
        raise TypeError("voice must be a name.")
    instructions = body.get("instructions", "")
    if not isinstance(instructions, str):
        raise TypeError("instructions must be text.")
    seed = body.get("seed")
    if seed is None:
        seed = int.from_bytes(os.urandom(4))
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer.")
    pauses = body.get("pauses", True)
    if not isinstance(pauses, bool):
        raise TypeError("pauses must be true or false.")

    def number(name, default, low, high):
        value = body.get(name, default)
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f"{name} must be from {low} through {high}.")
        return float(value)

    max_frames = frame_budget(text)
    if "max_seconds" in body:
        limit = number("max_seconds", None, 0, 600)
        if limit == 0:
            raise ValueError("max_seconds must be positive.")
        max_frames = max(1, round(limit * FRAME_RATE))
    return {
        "text": text,
        "voice": voice,
        "instructions": instructions.strip(),
        "seed": seed,
        "max_frames": max_frames,
        "explicit_limit": "max_seconds" in body,
        "pauses": pauses,
        "temperature": number("temperature", 0.75, 0, 2),
        "top_p": number("top_p", 0.5, 0, 1),
        "reference_cfg": number("reference_cfg", 1.4, 1, 5),
        "instruction_cfg": number("instruction_cfg", 2, 1, 5),
        "tag_cfg": number("tag_cfg", 1.5, 1, 5),
    }


class Server(ThreadingHTTPServer):
    """Answer status and voice requests while a single worker handles all MLX calls."""

    allow_reuse_address = True

    def __init__(
        self,
        address,
        worker: ThreadPoolExecutor,
        model: Model,
        stats: Statistics,
        voices: dict[str, tuple[Path, str | None]],
        interval: float,
    ):
        super().__init__(address, Handler)
        self.worker = worker
        self.stopping = threading.Event()
        self.model, self.stats, self.voices, self.interval = model, stats, voices, interval


def pcm16(audio: mx.array) -> bytes:
    return (np.clip(np.array(audio, np.float32), -1, 1) * 32767).round().astype("<i2").tobytes()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30

    @property
    def speech_server(self) -> Server:
        assert isinstance(self.server, Server)
        return self.server

    def _json(self, status: int, value: dict) -> None:
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str, parameter: str | None = None) -> None:
        self._json(status, {"error": {"message": message, "type": "invalid_request_error", "param": parameter}})

    def _is_local(self) -> bool:
        host = self.headers.get("Host", "")
        return self.headers.get("Origin") is None and any(
            host in (name, f"{name}:{self.speech_server.server_port}") for name in ("127.0.0.1", "localhost")
        )

    def do_GET(self) -> None:
        if not self._is_local():
            self._error(403, "This server takes requests of local programs only.")
        elif self.path == "/health":
            self._json(200, {"status": "ok"})
        elif self.path == "/v1/models":
            voices = [
                {"name": name, "language": "", "gender": "", "description": ""} for name in self.speech_server.voices
            ]
            speech = {
                "name": MODEL_ID,
                "task": "synthesis",
                "sample_rate": SAMPLE_RATE,
                "incremental": True,
                "voices": voices,
            }
            self._json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "speech": speech}]})
        else:
            self._error(404, f"Invalid URL (GET {self.path}).")

    def do_POST(self) -> None:
        if not self._is_local():
            return self._error(403, "This server takes requests of local programs only.")
        if self.path != "/v1/audio/speech":
            return self._error(404, f"Invalid URL (POST {self.path}).")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1 << 20:
                raise ValueError("The body must have from 1 byte to 1 MiB.")
            body = json.loads(self.rfile.read(size))
            options = arguments(body)
            voice = options.pop("voice")
            if voice != "none" and voice not in self.speech_server.voices:
                return self._error(400, f"There is no voice with the name {voice}.", "voice")
        except (ValueError, TypeError, RecursionError) as error:
            return self._error(400, str(error))
        recording, options["ref_text"] = self.speech_server.voices.get(voice, (None, None))
        options["ref_audio"] = str(recording) if recording else None
        self.speech_server.worker.submit(self._speak, options).result()

    def _check_client(self) -> None:
        if self.speech_server.stopping.is_set():
            raise ClientLeft
        readable, _, _ = select.select([self.connection], [], [], 0)
        if readable and not self.connection.recv(1, socket.MSG_PEEK):
            raise ClientLeft

    def _speak(self, options: dict) -> None:
        seed = options["seed"]
        server, start = self.speech_server, time.perf_counter()
        server.stats.reset()
        mx.reset_peak_memory()
        report = {"seed": seed, "outcome": "complete"}
        samples, first, has_head = 0, None, False
        pieces = generate(
            server.model, **options, report=report, interval=server.interval, check_client=self._check_client
        )
        try:
            for piece in pieces:
                data = pcm16(piece.audio)
                report["prompt_rows"] = piece.prompt["tokens"]
                report["prompt_seconds"] = round(piece.prompt["time"], 3)
                report["steps"] = piece.token_count
                if not data:
                    continue
                if not has_head:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-zonos3-pcm")
                    self.send_header("X-Sample-Rate", str(SAMPLE_RATE))
                    self.send_header("X-Speech-Seed", str(seed))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    has_head = True
                    first = time.perf_counter() - start
                self.wfile.write(struct.pack("<I", len(data)) + data)
                self.wfile.flush()
                samples += len(data) // 2
            if has_head:
                self.wfile.write(struct.pack("<I", 0))
            else:
                report["outcome"] = "no audio"
                self._error(500, "The model returned no audio.")
        except (ClientLeft, ConnectionError, TimeoutError):
            report["outcome"] = "client left"
        except ValueError as error:
            report["outcome"] = str(error)
            if not has_head:
                self._error(400, str(error))
        except Exception as error:  # noqa: BLE001 - report failures at the HTTP boundary
            traceback.print_exc()
            report["outcome"] = f"{type(error).__name__}: {error}"
            if not has_head:
                self._error(500, report["outcome"])
        finally:
            pieces.close()
            mx.clear_cache()
            self.close_connection = True
        seconds, audio = time.perf_counter() - start, samples / SAMPLE_RATE
        report.update(
            first_audio_seconds=round(first, 3) if first else None,
            total_seconds=round(seconds, 3),
            audio_seconds=round(audio, 3),
            real_time_factor=round(seconds / audio, 3) if audio else None,
            mlx_peak_gib=round(mx.get_peak_memory() / 2**30, 2),
            footprint_gib=round(footprint()[0] / 2**30, 2),
            footprint_peak_gib=round(footprint()[1] / 2**30, 2),
            **server.stats.summary(),
        )
        print(json.dumps(report), flush=True)

    def log_message(self, format, *args):  # the reports replace the log of requests
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve ZONOS3-Small (3-bit MLX) with its experts on disk.")
    parser.add_argument("--weights", type=Path, required=True, help="the directory of the 3-bit checkpoint")
    parser.add_argument("--port", type=int, default=8093)
    parser.add_argument(
        "--slots", type=int, default=32, help="the experts of each layer in memory, 96 MiB for each slot"
    )
    parser.add_argument("--interval", type=float, default=0.27, help="the seconds of audio in each piece")
    parser.add_argument("--add-voice", action="append", default=[], metavar="NAME=FILE",
                        help="a recording of 1 to 240 seconds; FILE.txt beside it can have its transcript")  # fmt: skip
    parser.add_argument(
        "--swap-limit", type=float, default=512, help="end when the swap of the host grows by more, in MB"
    )
    parser.add_argument("--memory-log", type=Path, help="a CSV file for the use of memory")
    options = parser.parse_args()
    if not 8 <= options.slots <= 256:
        parser.error("--slots must be from 8 through 256")
    if not math.isfinite(options.interval) or not 0 < options.interval <= 600:
        parser.error("--interval must be positive and at most 600 seconds")
    if not math.isfinite(options.swap_limit) or options.swap_limit < 0:
        parser.error("--swap-limit must be a nonnegative number of MB")
    if not 0 <= options.port <= 65535:
        parser.error("--port must be from 0 through 65535")

    voices: dict[str, tuple[Path, str | None]] = {}
    for item in options.add_voice:
        name, _, file = item.partition("=")
        recording = Path(file)
        if not name or name == "none" or name in voices or not recording.is_file():
            parser.error(f"--add-voice needs NAME=FILE with a file that exists: {item}")
        transcript = recording.with_name(recording.name + ".txt")
        voices[name] = (recording, transcript.read_text().strip() if transcript.is_file() else None)

    guard_memory(options.swap_limit, options.memory_log)
    mx.set_cache_limit(512 << 20)
    start = time.perf_counter()
    worker = ThreadPoolExecutor(1, "synthesis")
    model, stats = worker.submit(load_model, options.weights, options.slots).result()
    server = Server(("127.0.0.1", options.port), worker, model, stats, voices, options.interval)
    print(json.dumps({
        "ready": f"http://127.0.0.1:{server.server_port}",
        "load_seconds": round(time.perf_counter() - start, 2),
        "slots": options.slots,
        "footprint_gib": round(footprint()[0] / 2**30, 2),
        "footprint_peak_gib": round(footprint()[1] / 2**30, 2),
    }), flush=True)  # fmt: skip
    try:
        with server:
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stopping.set()
        worker.shutdown(cancel_futures=True)


if __name__ == "__main__":
    main()
