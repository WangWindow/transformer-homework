"""在作业目录执行 python -m unittest -v，可按类运行各阶段测试。"""
from pathlib import Path
import tempfile
import unittest
import torch
from torch import nn

from tokenizer import ByteBPE, merge_pair
from data import get_batch, prepare_data, split_text
from model import causal_attention, Config, TransformerLM
from engine import generate, lm_loss, train_step

torch.set_num_threads(2)


class BPE(unittest.TestCase):
    def test_nonoverlap(self):
        self.assertEqual(merge_pair([97, 97, 97], (97, 97), 256), [256, 97])

    def test_weighted_counts_and_tie(self):
        self.assertEqual(ByteBPE.fit("bc bc ab", 257).merges, [(98, 99)])
        self.assertEqual(ByteBPE.fit("bc ab", 257).merges, [(97, 98)])

    def test_priority_and_pieces(self):
        t = ByteBPE([(98, 99), (97, 98)])
        self.assertEqual(t.encode("abc"), [97, 256])
        self.assertEqual(ByteBPE.fit("a b!", 280).merges, [])

    def test_utf8_and_empty(self):
        t = ByteBPE.fit("the car the cat", 272)
        for s in ["", "猫🙂\n  A\tB", "the cart", "e\u0301", "bad\r\nline"]:
            self.assertEqual(t.decode(t.encode(s)), s)
        self.assertEqual(ByteBPE([]).encode("猫"), [0xE7, 0x8C, 0xAB])
        self.assertEqual(ByteBPE([]).decode([255], errors="replace"), "�")


class Data(unittest.TestCase):
    def test_split_and_fit(self):
        text = "a " * 900 + "猫" * 200
        tr, va = split_text(text)
        self.assertEqual(tr + va, text)
        self.assertLess(abs(len(tr) / len(text) - 0.9), 0.03)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.txt"
            path.write_bytes(text.encode())
            tok, x, y = prepare_data(path, 270)
        self.assertEqual(tok.merges, ByteBPE.fit(tr[:32768], 270).merges)
        self.assertEqual(tok.decode(x.tolist()), tr)
        self.assertEqual(tok.decode(y.tolist()), va)
        self.assertEqual((x.dtype, y.dtype), (torch.long, torch.long))

    def test_fit_prefix_and_line_endings(self):
        prefix = "x " * 16384
        text = prefix + "zz " * 2000 + "\r\n猫\rA\n" * 100
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "mixed.txt"
            path.write_bytes(text.encode("utf-8"))
            tok, train, val = prepare_data(path, 270)
        # 前 32768 个字符均为单字节、单单位的片；其后的 zz 才能形成新规则。
        self.assertEqual(tok.merges, [])
        self.assertEqual(tok.decode(train.tolist()) + tok.decode(val.tolist()), text)

    def test_batch(self):
        ids = torch.arange(5)
        a = torch.Generator().manual_seed(19)
        x, y = get_batch(ids, 64, 3, a)
        self.assertEqual(x.shape, (64, 3))
        self.assertTrue(torch.equal(x + 1, y))
        self.assertEqual(set(x[:, 0].tolist()), {0, 1})
        self.assertTrue(torch.equal(x, get_batch(ids, 64, 3, torch.Generator().manual_seed(19))[0]))
        with self.assertRaises(ValueError):
            get_batch(ids[:3], 1, 3, a)


class Network(unittest.TestCase):
    def test_dropout_only_during_training(self):
        torch.manual_seed(25)
        cfg = Config(32, context=8, width=16, heads=4, layers=2, dropout=0.4)
        model = TransformerLM(cfg)
        ids = torch.arange(8).unsqueeze(0)
        model.train()
        self.assertFalse(torch.equal(model(ids), model(ids)))
        model.eval()
        torch.testing.assert_close(model(ids), model(ids), rtol=0, atol=0)

    def test_mask_softmax_and_scaling(self):
        q = torch.tensor([[[[1., 0.], [2., 0.]]]])
        k = torch.tensor([[[[1., 0.], [0., 1.]]]])
        v = torch.tensor([[[[3., 0.], [0., 5.]]]])
        w = torch.softmax(torch.tensor([2.**0.5, 0.]), dim=0)
        z = causal_attention(q, k, v)
        torch.testing.assert_close(z[0, 0, 0], v[0, 0, 0])
        torch.testing.assert_close(z[0, 0, 1], w @ v[0, 0])

    def test_causal_prefix(self):
        torch.manual_seed(336)
        model = TransformerLM(Config(32, context=8, width=16, heads=4, layers=2)).eval()
        inp = torch.tensor([[1, 2, 3, 4], [1, 2, 8, 9]])
        logits = model(inp)
        self.assertEqual(logits.shape, (2, 4, 32))
        torch.testing.assert_close(logits[0, :2], logits[1, :2])
        torch.testing.assert_close(logits[:, :2], model(inp[:, :2]), atol=1e-5, rtol=1e-5)


class Training(unittest.TestCase):
    def test_loss(self):
        logits = torch.tensor([[[2., 0.], [0., 2.]]])
        expected = torch.log1p(torch.exp(torch.tensor(-2.)))
        torch.testing.assert_close(lm_loss(logits, torch.tensor([[0, 1]])), expected)

    def test_overfit_one_batch(self):
        torch.manual_seed(7)
        m = TransformerLM(Config(16, context=8, width=16, heads=2, layers=1))
        opt = torch.optim.AdamW(m.parameters(), lr=0.01)
        x = torch.arange(8)[None, :].repeat(2, 1)
        y = (x + 1) % 8
        initial = lm_loss(m(x), y).item()
        for _ in range(35):
            train_step(m, opt, x, y)
        self.assertLess(lm_loss(m(x), y).item(), initial * 0.5)

    def test_positive_temperature_uses_generator(self):
        class EqualLogits(nn.Module):
            def forward(self, ids):
                return torch.zeros(*ids.shape, 4)

        model = EqualLogits()
        prefix = torch.tensor([[3, 1]])
        def draw():
            return generate(model, prefix, 3, 32, 0.8, torch.Generator().manual_seed(19))

        first = draw()
        self.assertTrue(torch.equal(first, draw()))
        self.assertTrue(torch.equal(first[:, :2], prefix))
        self.assertEqual(first.shape, (1, 34))
        self.assertGreater(first[0, 2:].unique().numel(), 1)

    def test_generation_crops_and_extends(self):
        class NextID(nn.Module):
            def forward(self, ids):
                assert ids.size(1) <= 3
                return 12. * torch.nn.functional.one_hot((ids + 1) % 6, 6).float()
        ids = torch.tensor([[0, 1, 2, 3]])
        gen = torch.Generator().manual_seed(42)
        out = generate(NextID(), ids, 3, 4, 0., gen)
        self.assertEqual(out.tolist(), [[0, 1, 2, 3, 4, 5, 0, 1]])


if __name__ == "__main__":
    unittest.main()
