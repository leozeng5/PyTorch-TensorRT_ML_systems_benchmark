#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path
from typing import List, Dict, Any

import torch
import torch.nn as nn
import torch_tensorrt


# Optional: slightly better GPU matmul perf
torch.set_float32_matmul_precision("high")


class DeepConvNet(nn.Module):
    """
    Simple 3-layer Conv+ReLU stack:
    Conv1 -> ReLU -> Conv2 -> ReLU -> Conv3 -> ReLU
    This gives >5 ops so TensorRT will actually try to compile it.
    """
    def __init__(self, in_channels: int, mid_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size, padding=padding)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size, padding=padding)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size, padding=padding)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        return x


def build_model(in_channels: int, out_channels: int, kernel_size: int, device: torch.device) -> nn.Module:
    mid_channels = out_channels  # simple choice
    model = DeepConvNet(in_channels, mid_channels, out_channels, kernel_size)
    model.to(device)
    model.eval()
    return model


def build_tensorrt_module(
    base_model: nn.Module,
    batch_size: int,
    in_channels: int,
    height: int,
    width: int,
    device: torch.device,
) -> Any:
    """
    Compile the PyTorch model to a TensorRT-optimized module using Torch-TensorRT,
    specializing for this specific batch size.
    """
    if device.type != "cuda":
        raise RuntimeError("TensorRT backend only supports CUDA device")

    base_model.eval().to(device)

    example_input = torch.randn(batch_size, in_channels, height, width, device=device)

    trt_module = torch_tensorrt.compile(
        base_model,
        inputs=[torch_tensorrt.Input(example_input.shape)],
        enabled_precisions={torch.float32},
        truncate_long_and_double=True,
    )
    return trt_module



def make_input(
    batch_size: int,
    in_channels: int,
    height: int,
    width: int,
    device: torch.device,
) -> torch.Tensor:
    return torch.randn(batch_size, in_channels, height, width, device=device)


def run_benchmark_once(
    model: nn.Module,
    device: torch.device,
    batch_size: int,
    in_channels: int,
    height: int,
    width: int,
    warmup: int,
    iters: int,
) -> (float, float):
    x = make_input(batch_size, in_channels, height, width, device)

    # warmup
    for _ in range(warmup):
        with torch.no_grad():
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

    # timed
    start = time.perf_counter()
    for _ in range(iters):
        with torch.no_grad():
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    end = time.perf_counter()

    total_s = end - start
    avg_s = total_s / iters
    avg_ms = avg_s * 1000.0
    imgs_per_s = (batch_size * iters) / total_s if total_s > 0 else float("inf")
    return avg_ms, imgs_per_s


def benchmark_backend(
    backend: str,
    device_str: str,
    batch_sizes: List[int],
    warmup: int,
    iters: int,
    in_channels: int,
    out_channels: int,
    height: int,
    width: int,
    kernel_size: int,
) -> Dict[str, Any]:
    device = torch.device(device_str)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

    input_shape = torch.Size((1, in_channels, height, width))

    # Base PyTorch model
    base_model = build_model(in_channels, out_channels, kernel_size, device)

    results = []

    if backend in ("eager", "compiled"):
        if backend == "eager":
            model = base_model
        else:  # compiled
            model = torch.compile(base_model)

        for bs in batch_sizes:
            avg_ms, ips = run_benchmark_once(
                model=model,
                device=device,
                batch_size=bs,
                in_channels=in_channels,
                height=height,
                width=width,
                warmup=warmup,
                iters=iters,
            )
            print(f"[{backend}][{device_str}] batch={bs}: {avg_ms:.4f} ms, {ips:.1f} img/s")
            results.append({"batch_size": bs, "avg_ms": avg_ms, "imgs_per_s": ips})

    elif backend == "tensorrt":
        # 🔹 Build a separate TensorRT engine for each batch size
        for bs in batch_sizes:
            trt_model = build_tensorrt_module(
                base_model, bs, in_channels, height, width, device
            )
            avg_ms, ips = run_benchmark_once(
                model=trt_model,
                device=device,
                batch_size=bs,
                in_channels=in_channels,
                height=height,
                width=width,
                warmup=warmup,
                iters=iters,
            )
            print(f"[{backend}][{device_str}] batch={bs}: {avg_ms:.4f} ms, {ips:.1f} img/s")
            results.append({"batch_size": bs, "avg_ms": avg_ms, "imgs_per_s": ips})
    else:
        raise ValueError(f"Unknown backend: {backend}")

    return {
        "backend": backend,
        "device": device_str,
        "in_channels": in_channels,
        "out_channels": out_channels,
        "height": height,
        "width": width,
        "kernel_size": kernel_size,
        "warmup": warmup,
        "iters": iters,
        "results": results,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Conv+ReLU benchmark: eager / compiled / TensorRT")

    p.add_argument("--backend", type=str, choices=["eager", "compiled", "tensorrt"], default="eager")
    p.add_argument("--device", type=str, choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--batches", type=str, default="8,32,128", help="Comma-separated batch sizes (e.g. 8,32,128)")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--in-channels", type=int, default=3)
    p.add_argument("--out-channels", type=int, default=64)
    p.add_argument("--height", type=int, default=224)
    p.add_argument("--width", type=int, default=224)
    p.add_argument("--kernel-size", type=int, default=3)
    p.add_argument("--output-json", type=str, required=True)

    return p.parse_args()


def main() -> None:
    args = parse_args()
    batch_sizes = [int(x) for x in args.batches.split(",") if x.strip()]

    result = benchmark_backend(
        backend=args.backend,
        device_str=args.device,
        batch_sizes=batch_sizes,
        warmup=args.warmup,
        iters=args.iters,
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        height=args.height,
        width=args.width,
        kernel_size=args.kernel_size,
    )

    out_path = Path(args.output_json)
    with out_path.open("w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
