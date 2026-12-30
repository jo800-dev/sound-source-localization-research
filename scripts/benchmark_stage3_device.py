"""Synthetic training steps on the real Stage 3 CNN. No dataset or checkpoint access."""

import time

import torch

from ssl_research.stage3.model import CubeCNN
from ssl_research.stage3.physics import YAW, objective
from ssl_research.stage3.protocol import read_config


def run(device, group):
    torch.manual_seed(17)
    net = CubeCNN().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.001)
    batch = tuple(
        t.to(device)
        for t in (
            torch.rand(32, 8, 160),
            torch.randn(32, 28) * 0.001,
            torch.rand(32, 3),
            torch.randn(32, 8),
            torch.randn(32, 8),
            torch.rand(32),
        )
    )
    start = net.head[-1].weight.detach().clone()
    weights = read_config()["physics"]
    for i in range(25):
        if i == 5:
            if device == "mps":
                torch.mps.synchronize()
            t = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss, _ = objective(net, batch, group, weights, YAW[i % 3])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
        optimizer.step()
    if device == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - t
    assert torch.isfinite(loss) and not torch.equal(net.head[-1].weight, start)
    print(
        group,
        device,
        "ms/step",
        round(elapsed * 50, 2),
        "final loss",
        float(loss.detach()),
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for device in ("cpu", "mps"):
        for group in ("C", "E4"):
            run(device, group)
