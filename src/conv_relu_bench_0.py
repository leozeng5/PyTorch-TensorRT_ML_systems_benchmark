import time
import argparse
from dataclasses import dataclass, asdict
from typing import List, Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn


# -------------------------
# Model definition
# -------------------------

class SmallConvNet(nn.Module):
    """
    Compact CNN with 4 Conv+ReLU blocks:
      Conv2d(3 -> 32, 3x3) -> ReLU
      Conv2d(32 -> 64, 3x3) -> ReLU
      Conv2d(64 -> 64, 3x3) -> ReLU
      Conv2d(64 -> 64, 3x3) -> ReLU
    Plus a tiny head so we get logits.
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


BackendName = Literal["eager", "compiled"]


@dataclass
class BenchmarkResult:
    backend: BackendName
    device: str
    batch_size: int
    input_shape: List[int]
    iters: int
    warmup: int
    avg_latency_ms: float
    images_per_sec: float

    def to_dict(self) -> Dict:
        return asdict(self)


def build_model(device: torch.device) -> nn.Module:
    model = SmallConvNet()
    model.to(device)
    model.eval()
    return model


def build_compiled_model(model: nn.Module) -> nn.Module:
    if not hasattr(torch, "compile"):
        raise RuntimeError("This PyTorch version does not have torch.compile")
    # default backend; you can tweak (e.g. "inductor")
    compiled = torch.compile(model)
    return compiled


@torch.inference_mode()
def run_benchmark_once(
    model: nn.Module,
    device: torch.device,
    batch_size: int,
    iters: int,
    warmup: int,
    input_shape=(3, 128, 128),
) -> Tuple[float, float]:
    """
    Returns:
        avg_latency_ms, images_per_sec
    """
    c, h, w = input_shape
    x = torch.randn(batch_size, c, h, w, device=device)

    # Warm-up
    for _ in range(warmup):
        _ = model(x)

    # Timed loop
    start = time.perf_counter()
    for _ in range(iters):
        _ = model(x)
    end = time.perf_counter()

    total_time = end - start
    avg_latency = total_time / iters  # seconds
    avg_latency_ms = avg_latency * 1000.0
    images_per_sec = batch_size / avg_latency

    return avg_latency_ms, images_per_sec


def benchmark_backend(
    backend: BackendName,
    device_str: str,
    batch_sizes: List[int],
    iters: int,
    warmup: int,
    input_shape=(3, 128, 128),
) -> List[BenchmarkResult]:
    device = torch.device(device_str)
    results: List[BenchmarkResult] = []

    # Base eager model
    base_model = build_model(device)
    compiled_model: Optional[nn.Module] = None

    if backend == "compiled":
        compiled_model = build_compiled_model(base_model)

    for bs in batch_sizes:
        if backend == "eager":
            model = base_model
        elif backend == "compiled":
            assert compiled_model is not None
            model = compiled_model
        else:
            raise ValueError(f"Unknown backend {backend}")

        avg_ms, ips = run_benchmark_once(
            model=model,
            device=device,
            batch_size=bs,
            iters=iters,
            warmup=warmup,
            input_shape=input_shape,
        )

        results.append(
            BenchmarkResult(
                backend=backend,
                device=device_str,
                batch_size=bs,
                input_shape=[bs, *input_shape],
                iters=iters,
                warmup=warmup,
                avg_latency_ms=avg_ms,
                images_per_sec=ips,
            )
        )

    return results


def main():
    parser = argparse.ArgumentParser(description="Conv+ReLU fusion benchmark (CPU/Windows-friendly)")
    parser.add_argument(
        "--backend",
        type=str,
        choices=["eager", "compiled"],
        required=True,
        help="Which backend to benchmark.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Use 'cpu' on Windows (later 'cuda' on Linux GPU).",
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[8, 32, 128],
        help="Batch sizes to benchmark, e.g. --batch-sizes 8 32 128",
    )
    parser.add_argument("--iters", type=int, default=50, help="Number of measured iterations")
    parser.add_argument("--warmup", type=int, default=10, help="Number of warmup iterations")
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to write results as JSON",
    )

    args = parser.parse_args()

    results = benchmark_backend(
        backend=args.backend,
        device_str=args.device,
        batch_sizes=args.batch_sizes,
        iters=args.iters,
        warmup=args.warmup,
    )

    # Pretty print
    for r in results:
        print(
            f"[{r.backend}][{r.device}] batch={r.batch_size}: "
            f"{r.avg_latency_ms:.4f} ms, {r.images_per_sec:.1f} img/s"
        )

    if args.output_json is not None:
        import json
        with open(args.output_json, "w") as f:
            json.dump([r.to_dict() for r in results], f, indent=2)
        print(f"Saved results to {args.output_json}")


if __name__ == "__main__":
    main()
