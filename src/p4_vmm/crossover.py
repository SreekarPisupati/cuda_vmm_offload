"""PCIe roofline and offload-vs.-recompute crossover model."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class CrossoverPoint:
    bw_gbps: float
    peak_tflops: float
    crossover_flops_per_byte: float
    crossover_arith_intensity: float
    pcie_theoretical_gbps: float
    achieved_pct_of_roofline: float


def compute_crossover(
    achieved_h2d_gbps: float,
    peak_tflops: float,
    pcie_theoretical_gbps: float = 15.75,
) -> CrossoverPoint:
    """
    Offload beats recompute when T_h2d(bytes) < T_recompute(flops):
        bytes / BW_bytes_per_s < flops / (Peak_FLOPS)
        => flops / bytes > Peak_FLOPS / BW_bytes_per_s
    """
    if achieved_h2d_gbps <= 0.0 or peak_tflops <= 0.0:
        raise ValueError("achieved_h2d_gbps and peak_tflops must be positive")
    if pcie_theoretical_gbps <= 0.0:
        raise ValueError("pcie_theoretical_gbps must be positive")

    bw_bytes_s = achieved_h2d_gbps * 1e9
    peak_flops_s = peak_tflops * 1e12
    crossover_fpb = peak_flops_s / bw_bytes_s
    pct_roofline = (achieved_h2d_gbps / pcie_theoretical_gbps) * 100.0

    return CrossoverPoint(
        bw_gbps=round(achieved_h2d_gbps, 3),
        peak_tflops=round(peak_tflops, 3),
        crossover_flops_per_byte=round(crossover_fpb, 2),
        crossover_arith_intensity=round(crossover_fpb, 2),
        pcie_theoretical_gbps=round(pcie_theoretical_gbps, 3),
        achieved_pct_of_roofline=round(pct_roofline, 2),
    )


def run_dma_profiler(compute_iters: int = 256, exe_path: Path | None = None) -> dict:
    root = Path(__file__).resolve().parents[2]
    if exe_path is None:
        exe_path = root / "build" / ("dma_profiler.exe" if (root / "build" / "dma_profiler.exe").exists() else "dma_profiler")
    if not exe_path.exists():
        raise FileNotFoundError(f"dma_profiler binary not found at {exe_path}")
    out = subprocess.check_output([str(exe_path), str(compute_iters)], text=True, timeout=60)
    return json.loads(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DMA profiler and compute PCIe crossover.")
    parser.add_argument("--iters", type=int, default=256)
    parser.add_argument("--peak-tflops", type=float, default=8.9, help="FP32 peak TFLOPS (RTX 4050 Laptop ~8.9)")
    parser.add_argument("--pcie-roofline-gbps", type=float, default=15.75, help="PCIe 4.0 x8 ~15.75 GB/s")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    prof = run_dma_profiler(compute_iters=args.iters)
    h2d_gbps = prof["bandwidth_64mb_gbps"]["cudaHostRegister_h2d"]
    cross = compute_crossover(h2d_gbps, args.peak_tflops, args.pcie_roofline_gbps)
    payload = {"profiler": prof, "crossover": asdict(cross)}
    text = json.dumps(payload, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
