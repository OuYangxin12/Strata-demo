"""Isolate one-token native dispatch with fixed resident slots and a hot host cache."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from strata_edu.cache.expert_cache import ExpertCache
from strata_edu.loaders.gguf_io import ShardedGGUFReader
from strata_edu.loaders.qwen38_gguf import parse_qwen38_gguf_config
from strata_edu.runtime.moe_drive import MoEDrive
from strata_edu.storage.native_experts import NativeExpertStore, NativeLayout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    args = parser.parse_args()
    with ShardedGGUFReader(args.gguf) as reader:
        cfg = parse_qwen38_gguf_config(reader.metadata)
        layout = NativeLayout.inspect(reader, cfg)
    torch.manual_seed(77)
    x = torch.randn(1, cfg.hidden_dim, dtype=torch.float16, device="cuda")
    weights = torch.rand(1, 10, device="cuda").softmax(-1)
    ids = torch.arange(10, device="cuda").reshape(1, 10)
    with NativeExpertStore(args.gguf, cfg, layout, 32, True) as store:
        cache = ExpertCache(5, cfg.n_layers, cfg.n_experts, layout, device="cuda")
        cache.warmup_from_profile([(0, i) for i in range(0, 10, 2)], store)
        drive = MoEDrive(cache, store, layout, device="cuda", backend="triton", deterministic=True)
        try:
            timings = {False: [], True: []}
            reference = drive.forward_layer(0, x, ids, weights)
            for merged in (False, True, True, False):
                drive.adaptive_grouping = merged
                for _ in range(10):
                    result = drive.forward_layer(0, x, ids, weights)
                torch.testing.assert_close(result, reference, atol=0, rtol=0)
                for _ in range(100):
                    torch.cuda.synchronize()
                    start = perf_counter_ns()
                    result = drive.forward_layer(0, x, ids, weights)
                    # Exclude the trailing device fence, include route read and CUDA API waits.
                    timings[merged].append((perf_counter_ns() - start) / 1000)
                torch.testing.assert_close(result, reference, atol=0, rtol=0)
            print(json.dumps(dict(model=args.gguf.name, gpu=torch.cuda.get_device_name(),
                                  samples_per_mode=200, split_median_us=median(timings[False]),
                                  merged_median_us=median(timings[True])), indent=2))
        finally:
            drive.close()


if __name__ == "__main__":
    main()
