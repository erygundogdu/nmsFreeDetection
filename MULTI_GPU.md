# Single-host multi-GPU training

Run the training script once. Use visible CUDA indices in the order you want,
for example `--device 0 1` or `--device 0,1`. The first GPU handles validation
and checkpointing. Omitting the option selects GPU 0. Each GPU must fit its
own model and local batch.

## Paired distillation

```sh
python distill_v2.py --arch resnet18 --device 0 1 --save-dir runs/resnet18_dual
```

Each GPU processes two images together. Cross-image Gram and retrieval KL
operate within each pair. The default accumulation targets eight images per
optimizer update (four steps on one GPU, two on two GPUs, one on four GPUs).
Use `--accumulate N` to override it. Effective batch size is
`2 * number_of_GPUs * N`. The shuffled tail is dropped if it cannot fill
one pair per GPU. The last accumulation window can be shorter.

To resume an existing run after its previous process has stopped, point
`--save-dir` at the folder containing `last.pt` and add `--resume`.
For example, on a machine with the current run and both GPUs available:

```sh
python distill_v2.py --arch resnet18 --device 0 1 --resume --save-dir runs/distillation_resnet18_kl035
```

## Detection and original distillation

```sh
python train.py --data data.yaml --nc 3 --batch-size 8 --device 0 1
python distill.py --batch-size 1 --accumulate 4 --device 0 1
```

For detection, replace the YAML and class count with your dataset settings.
The detector splits the global batch evenly. In the original distillation
script the batch size is per GPU. Both examples use eight images per update.

## Execution

PyTorch builds with NCCL automatically launch one process per GPU using
DistributedDataParallel and a distributed sampler. Other builds, including
native Windows, use single-process DataParallel. No torchrun command is needed.
BatchNorm uses local batches. Multi-GPU results can differ from single-GPU
results due to pairing, local batch statistics and random sampling.
Metrics files contain aggregated training losses. GPU memory logs refer
to the primary GPU. Checkpoints use unwrapped model keys.
