# perf

GPU optimization workspace. Every change follows **profile → hypothesis → one change → measure → write up**.

| Folder | Contents |
|---|---|
| `bench/` | Fixed per-service benchmarks: streams per GPU, p50/p95 at target load, tokens/s, RTFx |
| `profiles/` | Nsight Systems / Nsight Compute / PyTorch profiler captures (large files go to object storage, not git) |
| `kernels/` | Custom Triton kernels + correctness tests + microbenchmarks vs PyTorch baseline |
| `reports/<service>/<date>.md` | Before/after report: profile, hypothesis, change, numbers, per-language quality check |

Levers covered: FP8/NVFP4 quantization, speculative decoding (MTP/EAGLE) and acceptance rates, prefix caching, chunked prefill, KV-cache sizing, CUDA graphs, torch.compile, TensorRT/TensorRT-LLM, batching windows, MPS/MIG GPU sharing, Little's-law capacity math.
