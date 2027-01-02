"""Small tests for the MLX server. No model, recording or network required."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mlx.core as mx
import numpy as np
from mlx_audio.tts.models.zonos3_small import prompt
from zonos3_generation import generate, guided_logits, prompts, without_directions
from zonos3_server import ExpertCache, Statistics, arguments, host_memory, pcm16


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.body = {"input": "[soft, exasperated sigh] I know.", "response_format": "framed_pcm"}

    def test_defaults(self):
        options = arguments(self.body)
        self.assertEqual(options["text"], self.body["input"])
        self.assertEqual(options["temperature"], 0.75)
        self.assertEqual(options["top_p"], 0.5)
        self.assertEqual(options["reference_cfg"], 1.4)
        self.assertEqual(options["instruction_cfg"], 2)
        self.assertEqual(options["tag_cfg"], 1.5)
        self.assertIs(options["pauses"], True)

    def test_explicit_values(self):
        custom = {
            "seed": 0,
            "temperature": 0,
            "reference_cfg": 5,
            "instruction_cfg": 1,
            "tag_cfg": 3.2,
            "top_p": 0,
            "pauses": False,
            "instructions": "Quietly.",
            "voice": "reader",
        }
        options = arguments(dict(self.body, max_seconds=2, **custom))
        for key, expected in custom.items():
            self.assertEqual(options[key], expected)
        self.assertEqual(options["max_frames"], 30)

    def test_invalid_values(self):
        for key, invalid in (
            ("seed", -1),
            ("seed", True),
            ("seed", 2**32),
            ("seed", 1.5),
            ("instructions", []),
            ("voice", {}),
            ("input", " "),
            ("top_p", 1.1),
            ("tag_cfg", float("nan")),
            ("instruction_cfg", 0),
            ("reference_cfg", 5.1),
            ("pauses", "false"),
            ("top_p", False),
            ("temperature", float("inf")),
            ("max_seconds", 0),
            ("response_format", "mp3"),
            ("topP", 1),
        ):
            with self.subTest(key=key, value=invalid), self.assertRaises((ValueError, TypeError)):
                arguments({**self.body, key: invalid})

    def test_memory_monitor_uses_a_decimal_point_in_every_locale(self):
        with patch("zonos3_server.subprocess.run") as run:
            run.return_value.stdout = "1\ntotal = 3072.00M  used = 2289.31M  free = 782.69M"
            self.assertEqual(host_memory(), (1, 2289.31))
            self.assertEqual(run.call_args.kwargs["env"]["LC_ALL"], "C")

    def test_pcm_clips_samples_and_writes_low_byte_first(self):
        self.assertEqual(pcm16(mx.array([-1.5, 0, 1.5])), b"\x01\x80\x00\x00\xff\x7f")


class GuidanceTests(unittest.TestCase):
    def layouts(self, text, voices=(), instructions=(), scales=(1.4, 2, 1.5)):
        # Use the real prompt layout with one token per character.
        tokens = SimpleNamespace(chat_text_ids=lambda s: list(map(ord, s)))
        model = SimpleNamespace(_tokens=lambda: tokens, lm=SimpleNamespace(c=SimpleNamespace(refcomp_x_tts=2)))
        return list(prompts(model, text, voices, instructions, True, *scales))

    def test_only_the_condition_being_measured_is_removed(self):
        voice = prompt.Voice(mx.zeros((1, 1)), "Hello.")
        text = "[soft, exasperated sigh] I know."
        layouts = self.layouts(text, [voice], ["Quietly."])
        self.assertEqual([scale for scale, _, _ in layouts], [1, 1.4, 2, 1.5])
        full, no_voice, no_instructions, no_tags = [parts for _, parts, _ in layouts]
        self.assertEqual(no_voice, full[:1] + full[3:])
        self.assertEqual(no_instructions, full[:-2] + full[-1:])
        self.assertEqual(no_tags[:-1], full[:-1])
        self.assertEqual([turns[0][1] for _, _, turns in layouts], [text, text, text, "I know."])

    def test_inactive_conditions_need_no_extra_prompt(self):
        self.assertEqual(len(self.layouts("Hello [pause:1.5] there.")), 1)
        self.assertEqual(len(self.layouts("[laughs]", instructions=["Laugh."], scales=(1, 1, 1))), 1)
        self.assertEqual(len(self.layouts("[laughs]")), 1)
        self.assertEqual(len(self.layouts("[speaker:1] Hi [speaker:2] [sighs]")), 1)

    def test_guidance_includes_long_directions(self):
        self.assertEqual(without_directions("[" + "a" * 80 + "] Hello."), "Hello.")
        self.assertIsNone(without_directions("[" + "a" * 81 + "] Hello."))

    def test_directions_leave_pauses_and_speakers_intact(self):
        text = "[speaker:1] Wait [sighs], [pause:1.5] what? [backchannel:speaker:2] [laughs] Yes."
        self.assertEqual(without_directions(text), "[speaker:1] Wait, [pause:1.5] what? [backchannel:speaker:2] Yes.")
        turns = self.layouts("[speaker:1] Hi [speaker:2] [louder] Hello.")
        self.assertEqual([turn[1] for turn in turns[1][2]], ["Hi", "Hello."])

    def test_guidance_adds_the_weighted_differences_to_the_full_logits(self):
        logits = [mx.array([[x]]) for x in (2.0, 1.0, 4.0, 6.0)]
        weights = mx.array([0.4, 1.0, 0.5])[:, None, None]
        self.assertAlmostEqual(guided_logits(logits, weights).item(), -1.6, places=6)
        self.assertIs(guided_logits(logits[:1], weights[:0]), logits[0])


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model._tokens.return_value.chat_text_ids.side_effect = lambda text: list(map(ord, text))
        self.model._voices.return_value = []
        self.model._prefill.return_value = SimpleNamespace(arrays=list), mx.zeros((1,)), 1
        self.model.lm.audio_logits.return_value = mx.zeros((10, 4098))
        self.model.lm.hidden.return_value = mx.zeros((1, 1))
        codec = self.model._load_decoder.return_value.stream.return_value
        codec.decode.return_value = codec.flush.return_value = np.zeros(1)
        self.options = arguments({"input": "Hi.", "response_format": "framed_pcm", "top_p": 0})
        self.options.pop("voice")
        self.options.update(ref_audio=None, ref_text=None, max_frames=1, interval=1, check_client=Mock(), report={})

    def test_invalid_speaker_is_a_request_error(self):
        self.options["text"] = "[speaker:17] Hello."
        with self.assertRaisesRegex(ValueError, "speaker"):
            list(generate(self.model, **self.options))
        self.model._prefill.assert_not_called()

    def test_unrequested_truncation_is_an_error(self):
        # Equal logits and top_p zero always pick the first code. Only the frame limit can stop this turn.
        with self.assertRaisesRegex(ValueError, "frame budget"):
            list(generate(self.model, **self.options))
        self.model._result.assert_not_called()

    def test_explicit_duration_limit_finishes_the_stream(self):
        self.options.update(explicit_limit=True, text="[speaker:1] Hello. [speaker:2] Hi.")
        self.assertEqual(len(list(generate(self.model, **self.options))), 1)
        self.assertEqual(self.options["report"]["outcome"], "duration limit")
        first_codes = self.model.lm.hidden.call_args_list[0].args[0].tolist()[0][:-1]
        self.assertEqual(first_codes, [0] * 10)


class CacheTests(unittest.TestCase):
    def test_eviction_keeps_requested_experts_and_recovers_from_read_errors(self):
        # Isolate the slot table from the on-disk tensors.
        with ThreadPoolExecutor(1) as readers:
            cache = ExpertCache.__new__(ExpertCache)
            cache.readers, cache.stats = readers, Statistics()
            cache.slot_of = np.full(4, -1)
            cache.expert_in = np.full(2, -1)
            cache.used = np.zeros(2, np.int64)
            cache.clock = 0
            cache._read = Mock(return_value=8)
            np.testing.assert_array_equal(cache.load(np.array([0, 1])), [0, 1])
            np.testing.assert_array_equal(cache.load(np.array([1, 2])), [1, 0])
            self.assertEqual(cache.stats.hits, 1)
            cache._read.side_effect = OSError
            with self.assertRaises(OSError):
                cache.load(np.array([2, 3]))
            cache._read.side_effect = None
            np.testing.assert_array_equal(cache.load(np.array([1, 2])), [1, 0])
            self.assertEqual(cache._read.call_count, 5)


if __name__ == "__main__":
    unittest.main()
