#!/usr/bin/env python3
"""Jetson'da ONNX modelinin gecikmesini ölçer ve results/jetson_results.json'a ekler.

Kullanım (Jetson Orin Nano):
    python3 scripts/jetson_benchmark.py --onnx results/onnx/small_cnn.onnx --provider tensorrt --fp16
    python3 scripts/jetson_benchmark.py --onnx results/onnx/small_cnn.onnx --provider cuda
    python3 scripts/jetson_benchmark.py --onnx results/onnx/small_cnn.onnx --provider cpu

Protokol: ısınma (varsayılan 50) + ölçüm (varsayılan 300) çalıştırma, tek görüntü (batch=1),
medyan ve p95 raporlanır. Güç modunu ve saat hızını ölçümden ÖNCE sabitle:
    sudo nvpmodel -m 0 && sudo jetson_clocks
"""
import argparse
import json
import pathlib
import platform
import time

import numpy as np
import onnxruntime as ort

PROVIDERS = {
    "cpu": ["CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "tensorrt": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--provider", choices=PROVIDERS, default="cuda")
    parser.add_argument("--fp16", action="store_true", help="TensorRT FP16 (yalnızca provider=tensorrt)")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--runs", type=int, default=300)
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--out", default="results/jetson_results.json")
    args = parser.parse_args()

    options = [{"trt_fp16_enable": args.fp16}] if args.provider == "tensorrt" else None
    chain = PROVIDERS[args.provider]
    session = ort.InferenceSession(
        args.onnx, providers=chain, provider_options=(options + [{}] * (len(chain) - 1)) if options else None)
    used = session.get_providers()[0]
    x = np.random.rand(1, 3, args.size, args.size).astype(np.float32)
    for _ in range(args.warmup):
        session.run(None, {"image": x})
    times = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        session.run(None, {"image": x})
        times.append((time.perf_counter() - t0) * 1000)

    record = {
        "model": pathlib.Path(args.onnx).stem,
        "precision": "fp16" if args.fp16 else "fp32",
        "provider": used,
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "fps": float(1000 / np.median(times)),
        "device": platform.node(),
        "runs": args.runs,
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(exist_ok=True)
    existing = json.loads(out.read_text()) if out.exists() else []
    existing.append(record)
    out.write_text(json.dumps(existing, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
