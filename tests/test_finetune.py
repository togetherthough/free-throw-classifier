import torch
import transformers as tf

from bench.finetune import evaluate_model, freeze_except_last, predict, train

SIZE, FRAMES = 32, 4


def _tiny_classifier(layers=3):
    cfg = tf.VideoMAEConfig(image_size=SIZE, patch_size=16, num_frames=FRAMES, tubelet_size=2,
                            hidden_size=32, num_hidden_layers=layers, num_attention_heads=2,
                            intermediate_size=64, use_mean_pooling=True, num_labels=2)
    torch.manual_seed(0)
    return tf.VideoMAEForVideoClassification(cfg)


def _toy_data(n, seed):
    """Label is encoded in the brightness of the last frames."""
    g = torch.Generator().manual_seed(seed)
    xs, ys = [], []
    for i in range(n):
        y = i % 2
        x = torch.randn(FRAMES, 3, SIZE, SIZE, generator=g) * 0.1
        x[FRAMES // 2:] += 1.5 if y else -1.5
        xs.append(x)
        ys.append(y)
    return xs, ys


def test_freeze_except_last_counts():
    m = _tiny_classifier(layers=3)
    total = sum(p.numel() for p in m.parameters())
    head_only = freeze_except_last(m, 0)
    one_block = freeze_except_last(m, 1)
    everything = freeze_except_last(m, -1)
    assert 0 < head_only < one_block < everything == total
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert len(trainable) == len(list(m.parameters()))


def test_freeze_keeps_frozen_weights_unchanged():
    m = _tiny_classifier()
    freeze_except_last(m, 1)
    frozen = {n: p.detach().clone() for n, p in m.named_parameters() if not p.requires_grad}
    train(m, _toy_data(8, 0), _toy_data(4, 1), epochs=1, lr=1e-3, log=lambda *_: None)
    for n, p in m.named_parameters():
        if n in frozen:
            assert torch.equal(p, frozen[n]), n


def test_train_learns_toy_task():
    m = _tiny_classifier()
    freeze_except_last(m, -1)
    _, hist = train(m, _toy_data(24, 0), _toy_data(8, 1), epochs=6, lr=1e-3, log=lambda *_: None)
    assert len(hist) == 6
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]
    assert max(h["val_acc"] for h in hist) >= 0.75
    metrics = evaluate_model(m, _toy_data(8, 2))
    assert metrics["accuracy"] >= 0.75


def test_predict_returns_probabilities():
    m = _tiny_classifier()
    p = predict(m, _toy_data(5, 0)[0], batch_size=2)
    assert p.shape == (5,)
    assert ((p >= 0) & (p <= 1)).all()
