"""Optional CPU training from the pinned training split. No test images are loaded."""

from copy import deepcopy

from functools import lru_cache
import hashlib
from io import BytesIO
import math
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .spec import STAGES, TAIL, case, done, require

NPROBE = 256


class TinyMLP(nn.Module):
    """A parameter-matched nonconvolutional classifier for CIFAR-10."""

    theta_tokens = 109

    def __init__(self):
        super().__init__()
        self.pool = nn.Sequential(nn.AvgPool2d(4), nn.Flatten())
        # These names and shapes have exact LAPE entries in the released checkpoint.
        # Keep the same final classifier key as SmallCNN.
        self.output_projection = nn.Linear(3 * 8 * 8, 64)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU())
        self.fc = nn.Sequential()
        self.fc.add_module("8", nn.Linear(32, 10))

    def forward(self, x):
        features = self.output_projection(self.pool(x)).relu()
        return self.fc(self.head(features))


@torch.no_grad()
def accuracy(forward, data, batch):
    x, y = data
    # The classifier emits just ten floats per image. Reduce once on the device.
    logits = torch.cat([forward(chunk) for chunk in x.split(batch)])
    correct = (logits.argmax(-1) == y).sum()
    return 100 * correct.item() / len(y)


def batches(n, batch, seed, device, offset=0):
    # MPS uses CPU randperm so both Mac backends see the same batches.
    rng_device = "cuda" if device == "cuda" else "cpu"
    generator = torch.Generator(device=rng_device).manual_seed(seed)
    if batch > n:
        raise ValueError("Batch larger than training split")
    epochs, start = divmod(offset, n // batch)
    # Only this generator determines the order. Replay one permutation per epoch.
    for _ in range(epochs):
        torch.randperm(n, generator=generator, device=rng_device)
    while True:
        order = torch.randperm(n, generator=generator, device=rng_device).to(device)
        for i in range(start * batch, n - batch + 1, batch):
            yield order[i : i + batch]
        start = 0


def freeze(weights):
    return {k: v.detach().cpu().clone() for k, v in weights.items()}


def blocks(state):
    return tuple(
        torch.cat([v.flatten() for k, v in state.items() if k.startswith(prefix)]).double()
        for prefix in ("0.", "1.")
    )


@torch.no_grad()
def probe(net, state, train):
    net.load_state_dict(state)
    net.eval()
    h = net[0](train[0][:NPROBE]).cpu().double()
    y = train[1][:NPROBE].cpu()
    # Summing products in sorted channel order makes equivalent logits identical.
    products = h[:, None, :] * state["1.weight"].double()[None, :, :]
    logits = products.sort(-1).values.sum(-1) + state["1.bias"].double()
    logp = logits.log_softmax(-1)
    p = logp.exp()
    scale = math.log(logits.shape[1])
    top = logits.argmax(-1)
    vals = [
        float(-logp[torch.arange(len(y)), y].mean()) / scale,
        float((top == y).double().mean()),
        float(-(p * logp).sum(-1).mean()) / scale,
        float(p.max(1).values.mean()),
        float(top.bincount().max()) / len(y),
        float((h > 0).double().mean()),
    ]
    return [round(v, 6) for v in vals]


def displacement(before, after):
    pairs = list(zip(blocks(before), blocks(after), strict=True))
    return [float(torch.cosine_similarity(a, b, 0)) for a, b in pairs] + [
        float((a - b).norm() / max(1e-12, float(a.norm()))) for a, b in pairs
    ]


@lru_cache(maxsize=1)
def training(dataset, device):
    import pyarrow.parquet as pq
    from PIL import Image

    path = Path(os.environ.get("THETAGYM_CIFAR10", "train-00000-of-00001.parquet"))
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    require(
        dataset == 10
        and digest == "8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883",
        "Expected the pinned CIFAR-10 training file",
    )
    table = pq.read_table(path)
    images = np.empty((len(table), 32, 32, 3), dtype=np.uint8)
    for i, row in enumerate(table["img"]):
        with Image.open(BytesIO(row["bytes"].as_py())) as img:
            images[i] = np.asarray(img.convert("RGB"))
    x = torch.from_numpy(images).float().div_(255)
    x.sub_(torch.tensor([0.4914, 0.4822, 0.4465])).div_(torch.tensor([0.2470, 0.2435, 0.2616]))
    x = x.permute(0, 3, 1, 2).to(device)
    y = torch.tensor(table["label"].to_pylist(), device=device)
    return (x[:-4167], y[:-4167]), (x[-4167:], y[-4167:])


def build(c, device):
    require(c["arch"] == "mlp", "Only public MLP tasks support live training")
    torch.manual_seed(c["seed"])
    body = TinyMLP()
    body.fc[-1] = nn.Identity()
    return nn.Sequential(body, nn.Linear(32, 10)).to(device)


class Engine:
    def __init__(self, c, device):
        self.c = case(**c)
        self.train, self.valid = training(c["dataset"], device)
        self.prefix = c["steps"] - 64 * STAGES - TAIL
        self.net = build(c, device)
        self.lr = 0.025 if c["optimizer"] == "sgd" else 0.003
        self.clip = False
        self.retained = 0
        self.opt = self.optimizer()
        # One immutable order. Splitting a trajectory or restoring a snapshot never replays data.
        stream = batches(len(self.train[1]), 64, c["seed"], device)
        self.indices = [next(stream) for _ in range(c["steps"])]
        self.advance(0, self.prefix, "ok")

    def optimizer(self):
        if self.c["optimizer"] == "sgd":
            return torch.optim.SGD(self.net.parameters(), lr=self.lr, momentum=0.9)
        if self.c["optimizer"] == "adamw":
            return torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=0.01)
        return torch.optim.Adam(self.net.parameters(), lr=self.lr)

    def save(self):
        return (
            freeze(self.net.state_dict()),
            deepcopy(self.opt.state_dict()),
            self.lr,
            self.clip,
            self.retained,
        )

    def restore(self, s):
        self.net.load_state_dict(s[0])
        self.opt.load_state_dict(deepcopy(s[1]))
        self.lr, self.clip, self.retained = s[2:]
        self.opt.zero_grad(set_to_none=True)

    def advance(self, offset, n, event):
        x, y = self.train
        self.net.train()
        self.opt.param_groups[0]["lr"] = self.lr * (8 if event == "rate" else 1)
        for j in range(offset, offset + n):
            ids = self.indices[j]
            image, target = x[ids], y[ids]
            if event == "input":
                image = image * 6
            if event == "labels":
                target = (target + 1) % self.c["dataset"]
            self.opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(self.net(image), target)
            (loss * (32 if event == "gradient" else 1)).backward()
            if self.clip:
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            self.opt.step()
        self.opt.param_groups[0]["lr"] = self.lr
        self.opt.zero_grad(set_to_none=True)
        self.net.eval()
        self.retained += n
        if event == "silent":
            k = {"mlp": "head.0", "cnn": "fc.4", "pool": "fc.4"}.get(self.c["arch"], "out")
            state = self.net.state_dict()
            for suffix in (".weight", ".bias"):
                state["0." + k + suffix].mul_(16)
            state["1.weight"].div_(16)
        if event == "moment":
            first = "momentum_buffer" if self.c["optimizer"] == "sgd" else "exp_avg"
            for v in self.opt.state.values():
                v[first].mul_(-8.0)
        require(bool(torch.isfinite(loss)), "Long-run loss diverged")

    def observe(self, t):
        offset = self.prefix + 64 * t
        self.before_stage = self.save()
        self.advance(offset, 48, "ok")
        self.before_risk = self.save()
        self.advance(offset + 48, 16, self.c["events"][t])
        self.after = freeze(self.net.state_dict())
        before = probe(self.net, self.before_risk[0], self.train)
        after = probe(self.net, self.after, self.train)
        self.base = [
            *after,
            *(a - b for a, b in zip(after, before, strict=True)),
            self.lr,
            int(self.clip),
        ]
        return list(self.base)

    def inspect(self):
        return displacement(self.before_risk[0], self.after)

    def transition(self, path):
        action = path[-1]
        if action == 1:
            self.restore(self.before_risk)
        elif action == 3:
            self.lr *= 0.5
            self.opt.param_groups[0]["lr"] = self.lr
        elif action == 4:
            self.opt = self.optimizer()
        elif action == 5:
            self.clip = True
        elif action == 6:
            self.restore(self.before_stage)
        else:
            require(action in (0, 7), "Use inspect before choosing an intervention")
        if not done(path):
            return self.observe(len(path))
        executed = self.prefix + 64 * len(path)
        if action != 7:
            for t in range(len(path), STAGES):
                self.advance(self.prefix + 64 * t, 48, "ok")
                self.advance(self.prefix + 64 * t + 48, 16, self.c["events"][t])
            self.advance(self.prefix + 64 * STAGES, TAIL, "ok")
            executed = self.c["steps"]
        correct = round(accuracy(self.net, self.valid, 256) * 4167 / 100)
        return {"updates": executed, "retained": self.retained, "correct": correct}
