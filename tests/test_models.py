import numpy as np
import pytest
import torch
import transformers as tf

from bench import models
from bench.models import SPECS, Spec, embed, preprocess

SIZE, FRAMES = 32, 4


def test_registry_is_consistent():
    assert len(SPECS) >= 6
    for name, s in SPECS.items():
        assert s.name == name
        assert s.kind in ("video", "image")
        assert s.n_frames > 0 and s.size > 0
        assert len(s.mean) == len(s.std) == 3


def test_preprocess_shape_and_normalisation():
    frames = np.full((3, 48, 80, 3), 255, np.uint8)
    x = preprocess(frames, 32, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    assert x.shape == (3, 3, 32, 32)
    assert torch.allclose(x, torch.ones_like(x))


def test_preprocess_center_crops():
    frames = np.zeros((1, 32, 96, 3), np.uint8)
    frames[:, :, 32:64] = 255          # bright middle third
    x = preprocess(frames, 32, (0, 0, 0), (1, 1, 1))
    assert x.min() > 0.99


def _tiny(family):
    common = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64)
    if family == "videomae":
        return tf.VideoMAEModel(tf.VideoMAEConfig(image_size=SIZE, patch_size=16, num_frames=FRAMES,
                                                  tubelet_size=2, use_mean_pooling=True, **common))
    if family == "timesformer":
        return tf.TimesformerModel(tf.TimesformerConfig(image_size=SIZE, patch_size=16, num_frames=FRAMES, **common))
    if family == "xclip":
        return tf.XCLIPModel(tf.XCLIPConfig(
            text_config=dict(vocab_size=100, **common),
            vision_config=dict(image_size=SIZE, patch_size=16, num_frames=FRAMES, mit_hidden_size=32,
                               mit_intermediate_size=64, mit_num_hidden_layers=1, mit_num_attention_heads=2, **common),
            projection_dim=32, prompt_layers=1, prompt_attention_heads=2, prompt_projection_dropout=0.0))
    if family == "clip":
        return tf.CLIPModel(tf.CLIPConfig(text_config=dict(vocab_size=100, **common),
                                          vision_config=dict(image_size=SIZE, patch_size=16, **common),
                                          projection_dim=16))
    if family == "siglip":
        return tf.SiglipModel(tf.SiglipConfig(text_config=dict(vocab_size=100, **common),
                                              vision_config=dict(image_size=SIZE, patch_size=16, **common)))
    if family == "dinov2":
        return tf.Dinov2Model(tf.Dinov2Config(image_size=SIZE, patch_size=16, **common))
    raise ValueError(family)


@pytest.mark.parametrize("family,kind,dim", [
    ("videomae", "video", 32), ("timesformer", "video", 32), ("xclip", "video", 32),
    ("clip", "image", 16), ("siglip", "image", 32), ("dinov2", "image", 32),
])
def test_embed_output_shapes(family, kind, dim):
    torch.manual_seed(0)
    spec = Spec("tiny", "none", family, kind, FRAMES, SIZE)
    frames = np.random.default_rng(0).integers(0, 256, (FRAMES, 40, 50, 3), dtype=np.uint8)
    out = embed(spec, _tiny(family), frames)
    assert out.dtype == np.float32
    assert out.shape == ((dim,) if kind == "video" else (FRAMES, dim))
    assert np.isfinite(out).all()


def test_embed_rejects_unknown_family():
    spec = Spec("x", "none", "nope", "video", FRAMES, SIZE)
    with pytest.raises(ValueError):
        embed(spec, torch.nn.Identity(), np.zeros((FRAMES, SIZE, SIZE, 3), np.uint8))


def test_load_backbone_rejects_unknown_family():
    with pytest.raises(ValueError):
        models.load_backbone(Spec("x", "none", "nope", "video", 1, 1))
