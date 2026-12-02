"""Foundation-model feature extractors.

Video models return one vector per clip, shape (D,).
Image models return one vector per frame, shape (T, D); the probe decides how
to pool over time.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
HALF = (0.5, 0.5, 0.5)


@dataclass(frozen=True)
class Spec:
    name: str
    hf_id: str
    family: str          # videomae | timesformer | xclip | vjepa2 | clip | siglip | dinov2
    kind: str            # "video" or "image"
    n_frames: int
    size: int
    mean: tuple = IMAGENET_MEAN
    std: tuple = IMAGENET_STD
    params_m: float = 0.0
    notes: str = field(default="", compare=False)


SPECS = {s.name: s for s in [
    Spec("videomae-s-k400", "MCG-NJU/videomae-small-finetuned-kinetics", "videomae", "video", 16, 224, params_m=22),
    Spec("videomae-b-k400", "MCG-NJU/videomae-base-finetuned-kinetics", "videomae", "video", 16, 224, params_m=86),
    Spec("timesformer-b-k400", "facebook/timesformer-base-finetuned-k400", "timesformer", "video", 8, 224,
         mean=HALF, std=HALF, params_m=121),
    Spec("xclip-b32", "microsoft/xclip-base-patch32", "xclip", "video", 8, 224,
         mean=CLIP_MEAN, std=CLIP_STD, params_m=197),
    Spec("vjepa2-l", "facebook/vjepa2-vitl-fpc64-256", "vjepa2", "video", 16, 256, params_m=326),
    Spec("clip-b32", "openai/clip-vit-base-patch32", "clip", "image", 16, 224,
         mean=CLIP_MEAN, std=CLIP_STD, params_m=88),
    Spec("siglip-b16", "google/siglip-base-patch16-224", "siglip", "image", 16, 224,
         mean=HALF, std=HALF, params_m=93),
    Spec("dinov2-s", "facebook/dinov2-small", "dinov2", "image", 16, 224, params_m=22),
]}


def preprocess(frames, size, mean, std):
    """uint8 (T, H, W, 3) -> float tensor (T, 3, size, size): short-side resize, center crop, normalize."""
    out = []
    for f in frames:
        h, w = f.shape[:2]
        s = size / min(h, w)
        f = cv2.resize(f, (max(size, round(w * s)), max(size, round(h * s))), interpolation=cv2.INTER_AREA)
        h, w = f.shape[:2]
        top, left = (h - size) // 2, (w - size) // 2
        out.append(f[top:top + size, left:left + size])
    x = torch.from_numpy(np.stack(out)).float().div(255.0).permute(0, 3, 1, 2)
    m = torch.tensor(mean).view(1, 3, 1, 1)
    sd = torch.tensor(std).view(1, 3, 1, 1)
    return (x - m) / sd


def load_backbone(spec):
    """Load the pretrained backbone for a spec (downloads weights)."""
    import transformers as tf
    if spec.family == "videomae":
        return tf.VideoMAEModel.from_pretrained(spec.hf_id)
    if spec.family == "timesformer":
        return tf.TimesformerModel.from_pretrained(spec.hf_id)
    if spec.family == "xclip":
        return tf.XCLIPModel.from_pretrained(spec.hf_id)
    if spec.family == "vjepa2":
        return tf.AutoModel.from_pretrained(spec.hf_id)
    if spec.family == "clip":
        return tf.CLIPModel.from_pretrained(spec.hf_id)
    if spec.family == "siglip":
        return tf.SiglipModel.from_pretrained(spec.hf_id)
    if spec.family == "dinov2":
        return tf.Dinov2Model.from_pretrained(spec.hf_id)
    raise ValueError(spec.family)


@torch.no_grad()
def embed(spec, model, frames):
    """Run the backbone on one clip of uint8 frames; returns np.float32 (D,) or (T, D)."""
    model.eval()
    x = preprocess(frames, spec.size, spec.mean, spec.std)
    fam = spec.family
    if fam == "videomae":
        h = model(pixel_values=x[None]).last_hidden_state      # (1, N, D)
        v = h.mean(1)
    elif fam == "timesformer":
        v = model(pixel_values=x[None]).last_hidden_state[:, 0]  # CLS
    elif fam == "xclip":
        v = model.get_video_features(pixel_values=x[None])
    elif fam == "vjepa2":
        v = model(pixel_values_videos=x[None]).last_hidden_state.mean(1)
    elif fam in ("clip", "siglip"):
        v = model.get_image_features(pixel_values=x)              # (T, D)
    elif fam == "dinov2":
        v = model(pixel_values=x).pooler_output                   # (T, D)
    else:
        raise ValueError(fam)
    if not torch.is_tensor(v):          # transformers>=5 returns an output object
        v = v.pooler_output
    v = v.float().cpu().numpy()
    return v[0] if spec.kind == "video" else v
