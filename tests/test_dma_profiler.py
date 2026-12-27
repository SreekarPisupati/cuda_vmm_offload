import pytest

from p4_vmm.crossover import compute_crossover, run_dma_profiler


def test_crossover_model_edge_cases():
    with pytest.raises(ValueError):
        compute_crossover(0.0, 8.9)
    with pytest.raises(ValueError):
        compute_crossover(12.0, 0.0)

    c = compute_crossover(achieved_h2d_gbps=12.0, peak_tflops=8.9, pcie_theoretical_gbps=15.75)
    assert c.crossover_flops_per_byte == pytest.approx(8.9e12 / 12e9, rel=1e-2)
    assert c.achieved_pct_of_roofline == pytest.approx((12.0 / 15.75) * 100.0, rel=1e-2)


def test_dma_profiler_pinned_and_overlap_beats_pageable():
    data = run_dma_profiler(compute_iters=256)
    bw = data["bandwidth_64mb_gbps"]
    assert bw["cudaHostRegister_h2d"] > bw["pageable_h2d"]
    assert bw["cudaMallocHost_h2d"] > bw["pageable_h2d"]

    ov = data["overlap_128mb"]
    assert ov["overlap_2stream_ms"] < ov["serial_pageable_ms"]
    assert ov["overlap_2stream_ms"] <= ov["serial_pinned_ms"] * 1.05
    assert ov["checksum"] > 0.0

    bypass = data["d2h_bypass"]
    assert len(bypass) == 4
    # At small batches (B <= 8), mean speedup from bypassing per-layer D2H sync must be > 1.05x
    small_batches = [row for row in bypass if row["batch"] <= 8]
    mean_small_speedup = sum(row["speedup"] for row in small_batches) / len(small_batches)
    assert mean_small_speedup > 1.05
