"""阶段 6 逐步加速表的可执行检查，使用极小的 CPU 模型。"""

import copy
import unittest
from dataclasses import asdict, replace

import numpy as np
import torch

from gpt2.model import GPT2
from gpt2.speedup import PADDED_VOCAB_SIZE, Stage, flops_per_token, pad_vocab, run_stage, stages
from gpt2.training import TrainConfig, load_optimizer_state, make_optimizer


class SpeedupTests(unittest.TestCase):
    def setUp(self):
        self.config = TrainConfig(block_size=8, num_layers=2, num_heads=2, embedding_dim=8, batch_size=2,
                                  accumulation_steps=2, steps=4, warmup_steps=0, peak_lr=1e-2, min_lr=1e-3)
        torch.manual_seed(self.config.seed)
        self.initial = GPT2(vocab_size=11, max_seq_len=8, embedding_dim=8, num_heads=2, num_layers=2).state_dict()
        self.tokens = (np.arange(200) * 7 % 11).astype(np.uint16)

    def train_row(self, stage):
        return run_stage(stage, self.initial, self.tokens, self.config, torch.device("cpu"), warmup=1)

    def test_each_row_turns_on_exactly_one_more_speedup(self):
        rows = stages()
        first = asdict(rows[0])
        self.assertTrue(not any(first[key] for key in ("tf32", "bf16", "compile", "sdpa", "fused_adamw")))
        for previous, current in zip(rows, rows[1:]):
            changed = [key for key, value in asdict(current).items() if key != "name" and asdict(previous)[key] != value]
            self.assertEqual(len(changed), 1, current.name)
        self.assertEqual(rows[-1].vocab_size, PADDED_VOCAB_SIZE)
        self.assertEqual([row.name for row in rows],
                         ["fp32", "+tf32", "+bf16", "+compile", "+sdpa", "+vocab50304", "+fused_adamw"])

    def test_padding_keeps_the_logits_of_real_tokens_and_the_shared_table(self):
        padded = pad_vocab(self.initial, 16, torch.Generator().manual_seed(0))
        self.assertTrue(torch.equal(padded["embeddings.wte.weight"][:11], self.initial["embeddings.wte.weight"]))
        self.assertIs(padded["lm_head.weight"], padded["embeddings.wte.weight"])
        small = GPT2(vocab_size=11, max_seq_len=8, embedding_dim=8, num_heads=2, num_layers=2)
        large = GPT2(vocab_size=16, max_seq_len=8, embedding_dim=8, num_heads=2, num_layers=2)
        small.load_state_dict(self.initial)
        large.load_state_dict(padded)
        x = torch.tensor([[1, 4, 2, 9, 0]])
        with torch.no_grad():
            self.assertTrue(torch.allclose(large(x)[..., :11], small(x), atol=1e-6))
        with self.assertRaises(ValueError):
            pad_vocab(self.initial, 10, torch.Generator())

    def test_flops_count_matrix_multiplies_once_per_shared_table(self):
        model = GPT2(vocab_size=11, max_seq_len=8, embedding_dim=8, num_heads=2, num_layers=2)
        # wte 11×8 与 lm_head 共享；每个 block：两层 LayerNorm 32、c_attn 8×24+24、c_proj 8×8+8、MLP 8×32+32 与 32×8+8；ln_f 16。
        block = 32 + (192 + 24) + (64 + 8) + (256 + 32) + (256 + 8)
        params = 88 + 2 * block + 16
        self.assertEqual(flops_per_token(model, 8), 6 * params + 12 * 2 * 8 * 8)

    def test_same_row_is_reproducible_and_sdpa_keeps_the_losses(self):
        eager = self.train_row(Stage("fp32", vocab_size=11))
        again = self.train_row(Stage("fp32", vocab_size=11))
        sdpa = self.train_row(Stage("sdpa", sdpa=True, vocab_size=11))
        self.assertEqual(eager["losses"], again["losses"])
        self.assertEqual(len(eager["losses"]), self.config.steps)
        np.testing.assert_allclose(sdpa["losses"], eager["losses"], atol=1e-5)
        self.assertEqual(eager["flops_per_token"], flops_per_token(
            GPT2(vocab_size=11, max_seq_len=8, embedding_dim=8, num_heads=2, num_layers=2), 8))

    def test_each_row_reads_the_same_consecutive_windows(self):
        # 若各行读到的数据不同，第一步 loss 就会不同；第一步之前权重完全相同。
        base = self.train_row(Stage("fp32", vocab_size=11))
        fused = self.train_row(Stage("fused", fused_adamw=True, vocab_size=11))
        np.testing.assert_allclose(fused["losses"], base["losses"], atol=1e-6)
        # 初始 logits 接近 0，softmax 近似均匀，补出 5 个词使首步 loss 多出约 log(16/11)。
        # 换成 50257 → 50304 时这个差约为 0.0009。
        padded = self.train_row(Stage("padded", vocab_size=16))
        self.assertAlmostEqual(padded["losses"][0] - base["losses"][0], np.log(16 / 11), delta=0.02)

    def test_fused_adamw_matches_the_default_update(self):
        torch.manual_seed(3)
        model = GPT2(vocab_size=11, max_seq_len=8, embedding_dim=8, num_heads=2, num_layers=1)
        twin = GPT2(vocab_size=11, max_seq_len=8, embedding_dim=8, num_heads=2, num_layers=1)
        twin.load_state_dict(model.state_dict())
        config = replace(self.config, num_layers=1)
        optimizers = [make_optimizer(model, config), make_optimizer(twin, config, fused=True)]
        self.assertFalse(optimizers[0].defaults["fused"])
        self.assertTrue(optimizers[1].defaults["fused"])
        x = torch.randint(11, (2, 8))
        for net, optimizer in zip((model, twin), optimizers):
            net(x).square().mean().backward()
            optimizer.step()
        for left, right in zip(model.parameters(), twin.parameters()):
            torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-5)


    def test_resuming_a_plain_adamw_checkpoint_keeps_the_fused_update(self):
        torch.manual_seed(5)
        config = replace(self.config, num_layers=1)
        plain_model = GPT2(vocab_size=11, max_seq_len=8, embedding_dim=8, num_heads=2, num_layers=1)
        plain = make_optimizer(plain_model, config)
        x = torch.randint(11, (2, 8))
        plain_model(x).square().mean().backward()
        plain.step()  # 第 1 步用普通 AdamW，存下它的状态，相当于旧断点。
        saved = copy.deepcopy(plain.state_dict())

        fused_model = GPT2(vocab_size=11, max_seq_len=8, embedding_dim=8, num_heads=2, num_layers=1)
        fused_model.load_state_dict(plain_model.state_dict())
        fused = make_optimizer(fused_model, config, fused=True)
        load_optimizer_state(fused, saved, fused=True)
        self.assertTrue(all(group["fused"] for group in fused.param_groups))
        self.assertTrue(all(values["step"].dtype == torch.float32 for values in fused.state.values()))

        for net, optimizer in ((plain_model, plain), (fused_model, fused)):  # 第 2 步两边对照。
            optimizer.zero_grad(set_to_none=True)
            net(x).square().mean().backward()
            optimizer.step()
        for left, right in zip(plain_model.parameters(), fused_model.parameters()):
            torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-5)

        # 反方向：融合实现的存档交给默认实现续训，fused 关闭，step 回到 CPU。
        back = make_optimizer(plain_model, config)
        load_optimizer_state(back, copy.deepcopy(fused.state_dict()), fused=False)
        self.assertFalse(any(group["fused"] for group in back.param_groups))
        self.assertTrue(all(values["step"].device.type == "cpu" for values in back.state.values()))


if __name__ == "__main__":
    unittest.main()
