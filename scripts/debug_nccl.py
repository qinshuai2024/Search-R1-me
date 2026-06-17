import os
import time

import torch
import torch.distributed as dist


def timed(label, fn):
    start = time.time()
    result = fn()
    torch.cuda.synchronize()
    elapsed = time.time() - start
    rank = dist.get_rank()
    print(f"[rank {rank}] {label}: {elapsed:.3f}s", flush=True)
    return result


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world = dist.get_world_size()
    name = torch.cuda.get_device_name(local_rank)
    print(f"[rank {rank}/{world}] local_rank={local_rank} device={name}", flush=True)

    small = torch.ones(16, device="cuda") * (rank + 1)
    timed("small all_reduce", lambda: dist.all_reduce(small))
    if rank == 0:
        expected = world * (world + 1) / 2
        print(f"[rank 0] small result first={small[0].item()} expected={expected}", flush=True)

    large_numel = int(os.environ.get("NCCL_DEBUG_NUMEL", "77072960"))
    dtype_name = os.environ.get("NCCL_DEBUG_DTYPE", "float32")
    dtype = getattr(torch, dtype_name)
    large = torch.empty(large_numel, dtype=dtype, device="cuda")
    if rank == 0:
        large.fill_(1)
    else:
        large.zero_()
    timed(f"large broadcast numel={large_numel} dtype={dtype_name}", lambda: dist.broadcast(large, src=0))
    print(f"[rank {rank}] large first={large[0].item()} last={large[-1].item()}", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
