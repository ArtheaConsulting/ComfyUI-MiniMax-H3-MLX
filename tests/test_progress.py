"""Exercise the node without loading model weights, Metal or a live server."""

import sys
import threading
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from nodes import MiniMaxH3Generate


class ProgressTests(unittest.TestCase):
    def run_node(self, server, bar):
        def generate(prompt, **kwargs):
            count = kwargs["num_inference_steps"] - 1
            for done in range(1, count + 1):
                kwargs["progress_callback"](done, count, 21.0 * (count - done))
            return SimpleNamespace(
                video=np.zeros((1, 32, 32, 3)), audio=np.zeros((2, 1)),
                sample_rate=32000, fps=24, seconds_per_step=21.0,
                total_seconds=130.0, block_cache_stats=None,
            )

        utils = ModuleType("comfy.utils")
        utils.ProgressBar = Mock(return_value=bar)
        modules = {
            "comfy": ModuleType("comfy"),
            "comfy.utils": utils,
            "server": SimpleNamespace(PromptServer=SimpleNamespace(instance=server)),
        }
        handle = SimpleNamespace(lock=threading.Lock(), pipeline=generate)
        with patch.dict(sys.modules, modules):
            MiniMaxH3Generate().generate(
                handle, "test", width=32, height=32, duration_seconds=1,
                steps=7, seed=0, drop_adaln=True, block_cache=False,
                block_cache_threshold=0.12, block_cache_depth=0.75,
                block_cache_max_consecutive=2, cache_text_conditioning=False,
                unique_id="4",
            )
        utils.ProgressBar.assert_called_once_with(6)

    def test_six_forwards_and_per_node_eta(self):
        server = SimpleNamespace(client_id="client", send_progress_text=Mock())
        bar = Mock()
        self.run_node(server, bar)
        self.assertEqual(bar.update_absolute.call_args_list, [call(i, 6) for i in range(1, 7)])
        messages = server.send_progress_text.call_args_list
        self.assertEqual(messages[1], call("Denoising 1/6 · ETA 1:45", "4", "client"))
        self.assertEqual(messages[3], call("Denoising 3/6 · ETA 1:03", "4", "client"))
        self.assertEqual(messages[-2], call("6/6 · Decoding video and audio…", "4", "client"))
        self.assertEqual(messages[-1], call("Generation complete", "4", "client"))

    def test_no_text_support(self):
        bar = Mock()
        self.run_node(SimpleNamespace(), bar)
        bar.update_absolute.assert_called_with(6, 6)

    def test_interrupt_propagates(self):
        bar = Mock()
        bar.update_absolute.side_effect = InterruptedError
        with self.assertRaises(InterruptedError):
            self.run_node(Mock(), bar)
