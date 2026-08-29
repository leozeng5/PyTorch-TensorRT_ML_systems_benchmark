#!/usr/bin/env python3
import argparse
import json
import time

import torch

# We assume torchvision is installed; if not, install it in this venv.
try:
    from torchvision.models import resnet18, ResNet18_Weights
    HAS_WEIGHTS = True
except Exception:
    from torchvision.models import resnet18
    HAS_WEIGHTS = False

try:
    import torch_tensorrt
    HAS_TRT = True
except Exception:
    HAS_TRT = False

BATCH_SIZES = [8, 32, 128]
INPUT_SHAPE = (3, 224, 224)  # C, H, W


def build_resnet(device: torch.device) -> torch.nn.Module:
    """
    Build a plain ResNet-18 (no pretrained weights) and move to device.
    """
    if HAS_WEIGHTS:
        model = resnet18(weights=None)
    else:
        # Older API
        model = resnet18(pretrained=False)
    model.eval()
    model.to(device)
    return model


def build_tensorrt_module(model: torch.nn.Module, batch_size: int, device: torch.device):
    """
    Compile a ResNet-18 to TensorRT for a fixed batch size.
    We deliberately specialize per batch to avoid dynamic-shape headaches.
    """
    if not HAS_TRT:
        raise RuntimeError("torch_tensorrt is not installed in this environment.")

    model = model.to(device).eval()
    example_input = torch.randn(batch_size, *INPUT_SHAPE, device=device)

    trt_mod = torch_tensorrt.compile(
        model,
        ir="dynamo",
        inputs=[torch_tensorrt.Input(
            example_input.shape,
            dtype=example_input.dtype,
        )],
        enabled_precisions={torch.float32},  # keep it simple and comparable
        debug=False,
    )
    return trt_mod


def benchmark_once(model, device: torch.device, batch_size: int, warmup: int = 10, iters: int = 50):
    """
    Run a simple latency benchmark, return (avg_ms, images_per_second).
    """
    x = torch.randn(batch_size, *INPUT_SHAPE, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()

    # Timed run
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
    end = time.perf_counter()

    total_s = end - start
    avg_ms = (total_s / iters) * 1000.0
    img_per_s = (batch_size * iters) / total_s
    return avg_ms, img_per_s


def benchmark_backend(backend: str, device: torch.device):
    """
    Run all BATCH_SIZES for a given backend+device and return a list of dicts.
    """
    results = []

    # Eager & compiled share the same base model; TRT recompiles per batch anyway.
    base_model = build_resnet(device)

    for batch_size in BATCH_SIZES:
        if backend == "eager":
            model = base_model  # already on device
        elif backend == "compiled":
            model = torch.compile(base_model, dynamic=False)
        elif backend == "tensorrt":
            if device.type != "cuda":
                raise ValueError("TensorRT backend only supports CUDA device.")
            model = build_tensorrt_module(base_model, batch_size, device)
        else:
            raise ValueError(f"Unknown backend: {backend}")

        avg_ms, ips = benchmark_once(model, device, batch_size)
        print(f"[{backend}][{device.type}] batch={batch_size}: {avg_ms:.4f} ms, {ips:.1f} img/s")

        results.append({
            "model": "resnet18",
            "backend": backend,
            "device": device.type,
            "batch_size": batch_size,
            "avg_ms": avg_ms,
            "img_per_s": ips,
        })

        # For CUDA, free as we go to keep memory under control.
        if device.type == "cuda":
            del model
            torch.cuda.empty_cache()

    return results


def main():
    parser = argparse.ArgumentParser(description="ResNet-18 benchmark: eager / compiled / TensorRT")
    parser.add_argument(
        "--backend",
        type=str,
        choices=["eager", "compiled", "tensorrt"],
        required=True,
        help="Which backend to benchmark.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "cuda"],
        required=True,
        help="Device to run on.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        required=True,
        help="Path to write JSON results.",
    )
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    device = torch.device(args.device)

    # Optional: give TF32 a fair shot when using compiled/TRT
    if device.type == "cuda":
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    results = benchmark_backend(args.backend, device)

    with open(args.output_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {args.output_json}")


if __name__ == "__main__":
    main()
