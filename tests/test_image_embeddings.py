import unittest

import mlx.core as mx
import numpy as np

from minimax_h3_mlx.text_encoder import _insert_image_embeddings


class ImageEmbeddingTests(unittest.TestCase):
    def check_positions(self, mask):
        original = np.arange(len(mask) * 2, dtype=np.float32).reshape(1, len(mask), 2)
        hidden = -np.arange(1, 2 * sum(mask) + 1, dtype=np.float16).reshape(-1, 2)
        expected = original.copy()
        expected[0, mask, :] = hidden
        result = _insert_image_embeddings(mx.array(original.copy()), mx.array([mask]), mx.array(hidden))
        self.assertEqual(result.dtype, mx.float32)
        np.testing.assert_array_equal(np.asarray(result), expected)

    def test_one_keyframe_preserves_labels_and_prompt(self):
        self.check_positions([False, True, True, False, False])

    def test_two_keyframes_preserve_order_across_text_gap(self):
        self.check_positions([False, True, True, False, False, True, True, True, False])

    def test_mismatch_rejects_broadcast_of_single_row(self):
        with self.assertRaisesRegex(ValueError, "Expected 2 image embeddings, got 1"):
            _insert_image_embeddings(mx.zeros((1, 3, 2)), mx.array([[True, False, True]]), mx.zeros((1, 2)))
