"""Bridge between the trained image models (checkpoints from the notebook) and the chatbot.
torch is only imported here, so the text part of the RAG works without it."""
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PLANTWILD_CLASSES = Path(__file__).resolve().parents[1] / "data" / "plantwild_classes.json"
PLANTWILD_DROPOUT = 0.3        # head used in the dissertation notebook: Dropout(0.3) + Linear
IMG_SIZE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def build_model(name, num_classes=4):
    import torch.nn as nn
    from torchvision import models as m
    if name == "ResNet50":
        net = m.resnet50(weights=None); net.fc = nn.Linear(net.fc.in_features, num_classes)
    elif name == "DenseNet121":
        net = m.densenet121(weights=None); net.classifier = nn.Linear(net.classifier.in_features, num_classes)
    elif name == "EfficientNet-B0":
        net = m.efficientnet_b0(weights=None); net.classifier[1] = nn.Linear(net.classifier[1].in_features, num_classes)
    elif name == "ConvNeXt-Tiny":
        net = m.convnext_tiny(weights=None); net.classifier[2] = nn.Linear(net.classifier[2].in_features, num_classes)
    elif name == "ViT-B/16":
        net = m.vit_b_16(weights=None); net.heads.head = nn.Linear(net.heads.head.in_features, num_classes)
    elif name == "EfficientNetV2-S":
        net = m.efficientnet_v2_s(weights=None); net.classifier[1] = nn.Linear(net.classifier[1].in_features, num_classes)
    elif name == "Swin-T":
        net = m.swin_t(weights=None); net.head = nn.Linear(net.head.in_features, num_classes)
    elif name == "MaxViT-T":
        net = m.maxvit_t(weights=None); net.classifier[5] = nn.Linear(net.classifier[5].in_features, num_classes, bias=False)
    else:
        raise ValueError(f"unknown model {name}")
    return net


def build_plantwild_convnext(num_classes):
    """ConvNeXt-Tiny exactly as in the PlantWild notebook: last Linear replaced by Dropout + Linear."""
    import torch.nn as nn
    from torchvision import models as m
    net = m.convnext_tiny(weights=None)
    net.classifier[2] = nn.Sequential(nn.Dropout(PLANTWILD_DROPOUT), nn.Linear(net.classifier[2].in_features, num_classes))
    return net


def resolve_path(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


@lru_cache(maxsize=2)
def _load_cached(path, device):
    import torch
    ckpt = torch.load(path, map_location=device, weights_only=True)      # tensors only, no pickled code
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:               # old format: model_name + class_names
        net = build_model(ckpt["model_name"], len(ckpt["class_names"]))
        net.load_state_dict(ckpt["model_state_dict"])
        net.plantwild = False
        return net.to(device).eval(), ckpt["model_name"], ckpt["class_names"]
    classes = json.loads(PLANTWILD_CLASSES.read_text(encoding="utf-8"))     # plain state_dict from the notebook
    net = build_plantwild_convnext(len(classes))
    net.load_state_dict(ckpt)
    net.plantwild = True
    return net.to(device).eval(), "ConvNeXt-Tiny", classes


def load_checkpoint(path, device="cpu"):
    """Accepts the notebook's .pth (plain state_dict, 89 PlantWild classes) or the older dict format."""
    return _load_cached(str(resolve_path(path)), device)


def preprocess(pil_image, device="cpu", plantwild=True):
    """PlantWild: ImageOps.fit to 256 x 256 (centre crop, keeps aspect ratio), then centre crop 224, as in the notebook."""
    import torch
    from PIL import ImageOps
    img = pil_image.convert("RGB")
    if plantwild:
        img = ImageOps.fit(img, (256, 256)).crop((16, 16, 240, 240))
    else:
        img = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    x = (arr - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)
    return torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device), arr


def _cam_layer(net, name):
    if name == "ResNet50": return net.layer4
    if name == "DenseNet121": return net.features.denseblock4
    if name == "ViT-B/16": return net.encoder.layers[-1]
    if name == "MaxViT-T": return net.blocks[-1]
    if name == "ConvNeXt-Tiny":
        return net.features
    return net.features[-1]


def _to_maps(t, name):
    if name == "ViT-B/16":
        t = t[:, 1:, :]
        n = int(t.shape[1] ** 0.5)
        return t.reshape(t.size(0), n, n, -1).permute(0, 3, 1, 2)
    if name == "Swin-T":
        return t.permute(0, 3, 1, 2)
    return t


def grad_cam(net, name, x):
    """Same Grad-CAM as in the notebook. Returns (cam 224x224 in 0..1, class index, probabilities)."""
    import torch
    import torch.nn.functional as F
    store = {}
    h = _cam_layer(net, name).register_forward_hook(lambda mod, i, o: store.update(a=o))
    logits = net(x)
    h.remove()
    cls = int(logits.argmax(1))
    grads = torch.autograd.grad(logits[0, cls], store["a"])[0]
    acts, grads = _to_maps(store["a"], name), _to_maps(grads, name)
    cam = F.relu((grads.mean(dim=(2, 3), keepdim=True) * acts).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().cpu().numpy(), cls, torch.softmax(logits, 1)[0].detach().cpu().numpy()


def summarize_cam(cam, thr=0.5):
    """Short text for the prompt: how much of the image is 'hot' and roughly where."""
    hot = cam > thr
    share = float(hot.mean())
    if share == 0:
        return "no region stood out in the heatmap"
    ys, xs = np.nonzero(hot)
    v = "upper" if ys.mean() < IMG_SIZE / 3 else "lower" if ys.mean() > 2 * IMG_SIZE / 3 else "middle"
    h = "left" if xs.mean() < IMG_SIZE / 3 else "right" if xs.mean() > 2 * IMG_SIZE / 3 else "centre"
    return f"about {share:.0%} of the image is highlighted, mostly in the {v} {h} part"


def diagnose(image_path, checkpoint_path, device="cpu"):
    """Image -> dict for AppleAdvisor.ask(). Also returns the cam so the caller can draw it."""
    from PIL import Image
    net, name, classes = load_checkpoint(checkpoint_path, device)
    x, arr = preprocess(Image.open(image_path), device, plantwild=getattr(net, 'plantwild', False))
    cam, cls, probs = grad_cam(net, name, x)
    order = np.argsort(probs)[::-1]
    diag = {"label": classes[int(order[0])], "confidence": float(probs[order[0]]),
            "runner_up": classes[int(order[1])], "runner_up_conf": float(probs[order[1]]),
            "top3": [(classes[int(i)], float(probs[i])) for i in order[:3]],
            "cam_summary": summarize_cam(cam), "model": name}
    return diag, cam, arr
