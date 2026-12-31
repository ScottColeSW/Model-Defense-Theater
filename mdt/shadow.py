"""Train many copies of the small network at once, for shadow-model attacks.

The copies share one GPU pass per step (torch.func.vmap), so 64 models cost little
more than one. Every copy has its own weights and its own training rows.
"""
import copy

import torch
from opacus.accountants.utils import get_noise_multiplier
from torch import nn
from torch.func import functional_call, grad, stack_module_state

from .common import CLASSES, DEVICE, make_net


def _private_grads(base, params, xb, yb, keep, noise, clip=1.0):
    """DP-SGD gradients for every model: clip each record's gradient, sum, add noise.

    keep: (models, records), which records each model drew for this step.
    """
    def record_loss(p, xi, yi):
        return nn.functional.cross_entropy(functional_call(base, p, (xi[None],)), yi[None])

    def one_model(p, xm, ym, km):
        g = torch.vmap(grad(record_loss), in_dims=(None, 0, 0))(p, xm, ym)
        norm = torch.stack([v.flatten(1).norm(dim=1) for v in g.values()]).norm(dim=0)
        scale = km * (clip / (norm + 1e-6)).clamp(max=1.0)
        return {name: torch.einsum("i,i...->...", scale, v) for name, v in g.items()}

    summed = torch.vmap(one_model, chunk_size=8)(params, xb, yb, keep)
    return {name: v + noise * clip * torch.randn_like(v) for name, v in summed.items()}


def train_many(x, y, rows, epochs, batch=60, lr=1e-3, dp=None, before_epoch=lambda: None):
    """rows: (models, n) index tensor, the training rows of each model. Returns stacked params.

    dp: None, or {"epsilon", "delta"} to train with DP-SGD. The noise level comes from
    Opacus' accountant. This batched version exists for speed in experiments; use
    Opacus itself, as inference.train_private does, for anything that needs a guarantee.
    """
    k, n = rows.shape
    nets = [make_net() for _ in range(k)]
    params, _ = stack_module_state(nets)
    params = {name: p.detach().to(DEVICE).requires_grad_() for name, p in params.items()}
    base = copy.deepcopy(nets[0]).to("meta")
    forward = torch.vmap(lambda p, xb: functional_call(base, p, (xb,)), randomness="different")
    opt = torch.optim.Adam(params.values(), lr=lr)
    x, y, rows = x.to(DEVICE), y.to(DEVICE), rows.to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    if dp:
        noise = get_noise_multiplier(target_epsilon=dp["epsilon"], target_delta=dp["delta"],
                                     sample_rate=batch / n, epochs=epochs)
    for _ in range(epochs):
        before_epoch()
        if dp:
            for _ in range(n // batch):
                # Each record joins each step independently, as the privacy accounting assumes.
                drawn = torch.rand(k, n, device=DEVICE) < batch / n
                width = int(drawn.sum(1).max())
                keep, spot = drawn.float().topk(width, dim=1)  # drawn records first, then padding
                pick = rows.gather(1, spot)
                grads = _private_grads(base, {m: p.detach() for m, p in params.items()},
                                       x[pick], y[pick], keep, noise)
                for name, p in params.items():
                    p.grad = grads[name] / batch
                opt.step()
            continue
        order = rows.gather(1, torch.rand(k, n, device=DEVICE).argsort(1))
        for i in range(0, n, batch):
            pick = order[:, i:i + batch]
            loss = loss_fn(forward(params, x[pick]).reshape(-1, CLASSES), y[pick].reshape(-1))
            opt.zero_grad()
            # Mean per model, summed over models: each copy gets its own ordinary gradient.
            loss.reshape(k, -1).mean(1).sum().backward()
            opt.step()
    return {name: p.detach() for name, p in params.items()}, base


@torch.no_grad()
def logits_many(params, base, x):
    """Outputs of every model on every row: (models, rows, classes)."""
    x = x.to(DEVICE)
    return torch.vmap(lambda p: functional_call(base, p, (x,)))(params).cpu()
