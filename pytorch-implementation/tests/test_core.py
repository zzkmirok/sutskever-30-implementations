"""
Tests for the core training framework and Paper 13 implementations.

Run with: pytest pytorch-implementation/tests/ -v
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import (
    GenericTask, MyTrainer, AccuracyMetric, PerplexityMetric, MSEMetric,
    EarlyStopping, ModelCheckpoint, set_seed, get_device, count_parameters,
)
from datasets import NextTokenDataset, CopyTaskDataset, SortingDataset


# ============================================================================
# Core Framework Tests
# ============================================================================

class TestMetrics:
    def test_accuracy_metric(self):
        metric = AccuracyMetric()
        preds = torch.tensor([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]])
        targets = torch.tensor([1, 0, 0])  # Correct: 1, 1, 0 → 2/3 accuracy
        metric.update(preds, targets)
        assert abs(metric.compute() - 2 / 3) < 1e-6

    def test_accuracy_reset(self):
        metric = AccuracyMetric()
        preds = torch.tensor([[0.9, 0.1]])
        targets = torch.tensor([0])
        metric.update(preds, targets)
        assert metric.compute() == 1.0
        metric.reset()
        assert metric.compute() == 0.0

    def test_perplexity_metric(self):
        metric = PerplexityMetric()
        # Perfect predictions should give low perplexity
        logits = torch.zeros(2, 5)  # 2 samples, 5 classes
        logits[0, 3] = 100.0  # very confident prediction for class 3
        logits[1, 1] = 100.0  # very confident prediction for class 1
        targets = torch.tensor([3, 1])
        metric.update(logits, targets)
        ppl = metric.compute()
        assert ppl < 1.1  # Near-perfect predictions → perplexity ≈ 1

    def test_mse_metric(self):
        metric = MSEMetric()
        preds = torch.tensor([1.0, 2.0, 3.0])
        targets = torch.tensor([1.0, 2.0, 3.0])
        metric.update(preds, targets)
        assert metric.compute() == 0.0

    def test_metric_clone(self):
        metric = AccuracyMetric()
        metric.update(torch.tensor([[0.9, 0.1]]), torch.tensor([0]))
        clone = metric.clone()
        assert clone.compute() == 0.0  # Clone should be reset
        assert metric.compute() == 1.0  # Original unchanged


class TestGenericTask:
    def test_task_creation(self):
        model = nn.Linear(10, 2)
        task = GenericTask(
            model=model,
            loss_fn=nn.CrossEntropyLoss(),
            metrics=[AccuracyMetric()],
        )
        assert task.device is not None
        assert task.model is not None

    def test_training_step(self):
        set_seed(42)
        model = nn.Linear(10, 2)
        task = GenericTask(
            model=model,
            loss_fn=nn.CrossEntropyLoss(),
            metrics=[AccuracyMetric()],
        )
        batch = (torch.randn(4, 10), torch.randint(0, 2, (4,)))
        result = task.training_step(batch)
        assert "loss" in result
        assert result["loss"] > 0

    def test_validation_step(self):
        model = nn.Linear(10, 2)
        task = GenericTask(
            model=model,
            loss_fn=nn.CrossEntropyLoss(),
        )
        batch = (torch.randn(4, 10), torch.randint(0, 2, (4,)))
        result = task.validation_step(batch)
        assert "loss" in result

    def test_dict_batch_unpacking(self):
        model = nn.Linear(10, 2)
        task = GenericTask(model=model, loss_fn=nn.CrossEntropyLoss())
        batch = {"x": torch.randn(4, 10), "y": torch.randint(0, 2, (4,))}
        result = task.training_step(batch)
        assert "loss" in result


class TestTrainer:
    def test_basic_training(self):
        set_seed(42)
        model = nn.Linear(10, 2)
        task = GenericTask(
            model=model,
            loss_fn=nn.CrossEntropyLoss(),
            metrics=[AccuracyMetric()],
        )

        # Simple dataset
        X = torch.randn(100, 10)
        y = torch.randint(0, 2, (100,))
        dataset = torch.utils.data.TensorDataset(X, y)
        loader = torch.utils.data.DataLoader(dataset, batch_size=16)

        trainer = MyTrainer(max_epochs=5, verbose=False)
        trainer.fit(task, loader, loader)

        assert len(trainer.history["train_loss"]) == 5
        assert trainer.history["train_loss"][-1] < trainer.history["train_loss"][0]

    def test_early_stopping(self):
        set_seed(42)
        model = nn.Linear(10, 2)
        task = GenericTask(model=model, loss_fn=nn.CrossEntropyLoss())

        X = torch.randn(50, 10)
        y = torch.randint(0, 2, (50,))
        dataset = torch.utils.data.TensorDataset(X, y)
        loader = torch.utils.data.DataLoader(dataset, batch_size=50)

        # Very tight early stopping — should stop before 100 epochs
        trainer = MyTrainer(
            max_epochs=100,
            callbacks=[EarlyStopping(patience=3, monitor="val_loss")],
            verbose=False,
        )
        trainer.fit(task, loader, loader)
        assert len(trainer.history["train_loss"]) < 100


class TestDatasets:
    def test_next_token_dataset(self):
        ds = NextTokenDataset(num_samples=10, seq_len=8, vocab_size=5)
        assert len(ds) == 10
        inp, tgt = ds[0]
        assert inp.shape == (7,)  # seq_len - 1
        assert tgt.shape == (7,)

    def test_copy_task_dataset(self):
        ds = CopyTaskDataset(num_samples=10, seq_len=5, vocab_size=8)
        src, tgt = ds[0]
        assert src.shape == (6,)  # seq_len + 1 (SOS + tokens)
        assert tgt.shape == (6,)  # seq_len + 1 (tokens + EOS)
        assert src[0] == CopyTaskDataset.SOS

    def test_sorting_dataset(self):
        ds = SortingDataset(num_samples=10, seq_len=5, vocab_size=10)
        inp, tgt = ds[0]
        assert inp.shape == (5,)
        # Target should be sorted version of input
        sorted_inp, _ = torch.sort(inp)
        assert torch.equal(tgt, sorted_inp)


# ============================================================================
# Paper 13 Tests
# ============================================================================

class TestTransformerVersionA:
    def test_transformer_lm_shape(self):
        from papers.paper_13_transformer.version_a_highlevel import TransformerLM
        model = TransformerLM(vocab_size=100, d_model=64, nhead=4, num_layers=2, d_ff=128)
        x = torch.randint(0, 100, (2, 16))
        out = model(x)
        assert out.shape == (2, 16, 100)

    def test_transformer_seq2seq_shape(self):
        from papers.paper_13_transformer.version_a_highlevel import TransformerSeq2Seq
        model = TransformerSeq2Seq(
            src_vocab_size=100, tgt_vocab_size=80,
            d_model=64, nhead=4, num_encoder_layers=2, num_decoder_layers=2, d_ff=128,
        )
        src = torch.randint(0, 100, (2, 12))
        tgt = torch.randint(0, 80, (2, 8))
        out = model(src, tgt)
        assert out.shape == (2, 8, 80)


class TestTransformerVersionB:
    def test_scaled_dot_product_attention(self):
        from papers.paper_13_transformer.version_b_scratch import ScaledDotProductAttention
        attn = ScaledDotProductAttention()
        Q = torch.randn(2, 4, 8, 16)  # (B, heads, seq, d_k)
        K = torch.randn(2, 4, 8, 16)
        V = torch.randn(2, 4, 8, 16)
        out, weights = attn(Q, K, V)
        assert out.shape == (2, 4, 8, 16)
        assert weights.shape == (2, 4, 8, 8)
        # Weights should sum to 1 along last dim
        assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 4, 8), atol=1e-5)

    def test_multi_head_attention(self):
        from papers.paper_13_transformer.version_b_scratch import MultiHeadAttention
        mha = MultiHeadAttention(d_model=64, num_heads=4)
        x = torch.randn(2, 10, 64)
        out, weights = mha(x, x, x)
        assert out.shape == (2, 10, 64)
        assert weights.shape == (2, 4, 10, 10)

    def test_transformer_lm_scratch_shape(self):
        from papers.paper_13_transformer.version_b_scratch import TransformerLMScratch
        model = TransformerLMScratch(vocab_size=100, d_model=64, num_heads=4, num_layers=2, d_ff=128)
        x = torch.randint(0, 100, (2, 16))
        out = model(x)
        assert out.shape == (2, 16, 100)

    def test_causal_masking(self):
        """Changing future tokens should not affect past predictions."""
        from papers.paper_13_transformer.version_b_scratch import TransformerLMScratch
        set_seed(42)
        model = TransformerLMScratch(vocab_size=20, d_model=32, num_heads=4, num_layers=2, d_ff=64, dropout=0.0)
        model.eval()

        x1 = torch.randint(0, 20, (1, 10))
        x2 = x1.clone()
        x2[0, 5:] = torch.randint(0, 20, (5,))

        out1 = model(x1)
        out2 = model(x2)
        # Predictions for first 5 positions should be identical
        assert torch.allclose(out1[0, :5], out2[0, :5], atol=1e-5)

    def test_encoder_decoder_scratch(self):
        from papers.paper_13_transformer.version_b_scratch import TransformerSeq2SeqScratch
        model = TransformerSeq2SeqScratch(
            src_vocab_size=50, tgt_vocab_size=40,
            d_model=64, num_heads=4, num_encoder_layers=2,
            num_decoder_layers=2, d_ff=128, dropout=0.0,
        )
        src = torch.randint(0, 50, (2, 12))
        tgt = torch.randint(0, 40, (2, 8))
        out = model(src, tgt)
        assert out.shape == (2, 8, 40)

    def test_overfit_small_batch(self):
        """Model should be able to memorize a tiny dataset."""
        from papers.paper_13_transformer.version_b_scratch import TransformerLMScratch
        set_seed(42)
        model = TransformerLMScratch(vocab_size=10, d_model=32, num_heads=2, num_layers=1, d_ff=64, dropout=0.0)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        x = torch.randint(0, 10, (2, 8))
        y = torch.randint(0, 10, (2, 8))

        initial_loss = None
        for _ in range(200):
            logits = model(x)
            loss = nn.functional.cross_entropy(logits.reshape(-1, 10), y.reshape(-1))
            if initial_loss is None:
                initial_loss = loss.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        assert loss.item() < initial_loss * 0.1


# ============================================================================
# Run tests
# ============================================================================

if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
