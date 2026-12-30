"""Single-host CUDA training with NCCL DDP or a single-process DataParallel fallback."""
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler


_local_ids = ()


def local_replicas():
    return len(_local_ids) or 1


def gpu_count():
    return world_size() * local_replicas()


def add_device_argument(parser):
    parser.add_argument('--device', nargs='+', default=['0'], metavar='ID',
                        help='Visible CUDA indices, e.g. --device 0 1 or --device 0,1')


def parse_devices(values, allow_cpu=False):
    if isinstance(values, str):
        values = [values]
    ids = [part.strip() for value in values for part in value.split(',')]
    if allow_cpu and ids == ['cpu']:
        return ['cpu']
    devices = []
    for name in ids:
        index = '0' if name == 'cuda' else name.removeprefix('cuda:')
        if not index.isdecimal():
            raise ValueError(f'Invalid GPU {name!r}. Use --device 0 1.')
        devices.append(f'cuda:{int(index)}')
    if not devices or len(set(devices)) != len(devices):
        raise ValueError('Specify each GPU exactly once.')
    count = torch.cuda.device_count()
    if any(torch.device(d).index >= count for d in devices):
        raise ValueError(f'Requested {devices}, but only {count} CUDA device(s) are visible.')
    return devices


def launch(worker, args, *, allow_cpu=False):
    devices = parse_devices(args.device, allow_cpu)
    if len(devices) == 1:
        args.device = devices[0]
        if args.device != 'cpu':
            torch.cuda.set_device(args.device)
        return worker(args)

    if not dist.is_nccl_available():
        # Windows CUDA builds may advertise Gloo without a usable transport.
        global _local_ids
        args.device = devices[0]
        torch.cuda.set_device(args.device)
        _local_ids = tuple(torch.device(d).index for d in devices)
        print(f'DataParallel on {devices}', flush=True)
        try:
            return worker(args)
        finally:
            _local_ids = ()

    backend = 'nccl'
    print(f'DDP {backend} on {devices}', flush=True)
    # A private rendezvous file avoids port conflicts between independent runs.
    with TemporaryDirectory() as tmp:
        mp.spawn(_worker, args=(devices, backend, str(Path(tmp) / 'store'), worker, args),
                 nprocs=len(devices), join=True)


def _worker(rank, devices, backend, path, worker, args):
    args.device = devices[rank]
    if args.device != 'cpu':
        torch.cuda.set_device(args.device)
    store = dist.FileStore(path, len(devices))
    dist.init_process_group(backend, store=store, rank=rank, world_size=len(devices),
                            timeout=timedelta(minutes=60))
    try:
        worker(args)
    finally:
        dist.destroy_process_group()


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def log(*args, **kwargs):
    if rank() == 0:
        print(*args, **kwargs)


def barrier():
    if world_size() > 1:
        dist.barrier()


def loader_context(workers):
    # Do not fork DataLoader workers after initializing NCCL.
    return 'spawn' if workers and world_size() > 1 else None


def wrap(model, *, find_unused_parameters=False):
    if _local_ids:
        return torch.nn.DataParallel(model, device_ids=list(_local_ids))
    if world_size() == 1:
        return model
    device = next(model.parameters()).device
    ids = [device.index] if device.type == 'cuda' else None
    return DistributedDataParallel(model, device_ids=ids,
                                   find_unused_parameters=find_unused_parameters)


def accumulate(model, update):
    return model.no_sync() if not update and isinstance(model, DistributedDataParallel) else nullcontext()


def sampler(dataset, seed=0, drop_last=False):
    if world_size() == 1:
        return None
    return DistributedSampler(dataset, shuffle=True, seed=seed, drop_last=drop_last)


def mean_metrics(metrics, device):
    if world_size() == 1:
        return metrics
    values = torch.tensor(list(metrics.values()), dtype=torch.float64, device=device)
    dist.all_reduce(values)
    return dict(zip(metrics, (values / world_size()).tolist()))
