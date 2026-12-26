import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch


@unittest.skipUnless(find_spec("funasr"), "the encoder requires FunASR")
class PaddedEncoderTest(unittest.TestCase):
    """Run masking and length validation on a small SAN-M encoder."""

    def setUp(self):
        from model import SenseVoiceEncoderSmall

        torch.manual_seed(7)
        self.encoder = SenseVoiceEncoderSmall(
            input_size=8, output_size=8, attention_heads=2, num_blocks=1,
            tp_blocks=0, linear_units=16, kernel_size=3,
        ).eval()

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_sanm_attention_matches_eager(self):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        from model import MultiHeadedAttentionSANM

        # Compare the two float32 algorithms without hardware-specific TF32 rounding.
        self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
        torch.set_float32_matmul_precision("highest")
        attention = MultiHeadedAttentionSANM(2, 64, 64, 0.1, 3).cuda().eval()
        features = torch.randn(3, 37, 64, device="cuda")
        lengths = torch.tensor([37, 23, 0], device="cuda")
        valid = torch.arange(37, device="cuda")[None, None, :] < lengths[:, None, None]
        for mask in (None, valid):
            with self.subTest(padded=mask is not None), patch(
                "torch.nn.functional.scaled_dot_product_attention",
                wraps=torch.nn.functional.scaled_dot_product_attention,
            ) as sdpa:
                with torch.enable_grad():
                    expected = attention(features, mask).detach()
                sdpa.assert_not_called()
                with torch.inference_mode():
                    actual = attention(features, mask)
                    sdpa.assert_called_once()
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
                    # Fully masked rows must also stay finite on the math backend.
                    with sdpa_kernel(SDPBackend.MATH):
                        fallback = attention(features, mask)
                    torch.testing.assert_close(fallback, expected, atol=1e-5, rtol=1e-5)

    @torch.inference_mode()
    def test_valid_frames_match_trimmed_inputs(self):
        features = torch.randn(2, 43, 8)
        lengths = torch.tensor([32, 29])
        batch, returned_lengths = self.encoder(features.clone(), lengths)
        self.assertEqual(returned_lengths.tolist(), lengths.tolist())
        for i, length in enumerate(lengths.tolist()):
            single, _ = self.encoder(features[i:i + 1, :length].clone(), lengths[i:i + 1])
            torch.testing.assert_close(batch[i:i + 1, :length], single)

    @torch.inference_mode()
    def test_declared_length_cannot_exceed_input_width(self):
        with self.assertRaisesRegex(RuntimeError, "Frame counts must be within"):
            self.encoder(torch.randn(1, 8, 8), torch.tensor([9]))

    @torch.inference_mode()
    def test_bfloat16_lengths_keep_the_last_frame(self):
        features = torch.randn(1, 260, 8)
        lengths = torch.tensor([260], dtype=torch.bfloat16)
        expected, _ = self.encoder(features.clone(), lengths.long())
        actual, counts = self.encoder(features.clone(), lengths)
        self.assertEqual(counts.tolist(), [260])
        torch.testing.assert_close(actual, expected)
        with self.assertRaisesRegex(RuntimeError, "Frame counts must be within"):
            self.encoder(features[:, :259], lengths)

    @torch.inference_mode()
    def test_invalid_fbank_batch_fails_before_decoding(self):
        from model import SenseVoiceSmall

        model = SimpleNamespace(
            lid_dict={"zh": 0}, textnorm_dict={"woitn": 0}, blank_id=0,
            embed=torch.nn.Embedding(3, 8), encoder=self.encoder,
            ctc=SimpleNamespace(log_softmax=lambda x: x.log_softmax(-1)),
        )
        tokenizer = Mock()
        for counts, message in [([8, 9], "Declared 9"), ([8, -1], "Declared -1"), ([8], "one frame count")]:
            lengths = torch.tensor(counts)
            with self.subTest(counts=counts), self.assertRaisesRegex(ValueError, message):
                SenseVoiceSmall.inference(
                    model, torch.randn(2, 8, 8), data_lengths=lengths, key=["a", "b"],
                    tokenizer=tokenizer, data_type="fbank", device="cpu", language="zh",
                )
            self.assertEqual(lengths.tolist(), counts)
        tokenizer.decode.assert_not_called()

    @torch.inference_mode()
    def test_inference_uses_current_output_directory(self):
        """Keep each directory's results even when inference returns to it later."""
        from funasr.tokenizer.char_tokenizer import CharTokenizer
        from model import SenseVoiceSmall

        model = SenseVoiceSmall(
            input_size=8, vocab_size=4, encoder="SenseVoiceEncoderSmall",
            encoder_conf=dict(output_size=8, attention_heads=2, num_blocks=1,
                              tp_blocks=0, linear_units=16, kernel_size=3),
        ).eval()
        tokenizer = CharTokenizer(token_list=["<blank>", "<unk>", "a", "b"])
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "first", Path(tmp) / "second"
            lines = []
            writers = set()
            for key, directory in [("a", first), ("b", str(first)), ("c", second), ("d", first)]:
                results, _ = model.inference(
                    torch.zeros(1, 8, 8), key=[key], tokenizer=tokenizer,
                    data_type="fbank", device="cpu", output_dir=directory,
                )
                lines.append(f"{key} {results[0]['text']}\n")
                writers.add(model.writer)
            for writer in writers:
                writer.close()
            self.assertEqual((first / "1best_recog/text").read_text(), lines[0] + lines[1] + lines[3])
            self.assertEqual((second / "1best_recog/text").read_text(), lines[2])
