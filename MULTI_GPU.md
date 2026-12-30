# Single-host multi-GPU training

Run the training script once. Use visible CUDA indices in the order you want,
for example `--device 0 1` or `--device 0,1`. The first GPU handles validation
and checkpointing. Omitting the option selects GPU 0. Each GPU must fit its
own model and local batch.

## Paired distillation

```sh
python distill_v2.py --arch resnet18 --device 0 1 --save-dir runs/resnet18_dual
```

`--batch-size` is the total number of images in a forward pass. It must be
a positive multiple of twice the GPU count. By default each GPU receives two
images. A larger batch is processed in a single forward pass per GPU.
The loss averages independent adjacent pairs from the shuffled batch, keeping
cross-image Gram and retrieval KL local to each pair. Validation keeps its
original fixed pairs. Learning rates do not automatically scale with batch size.

| GPUs | --batch-size | Images per GPU | --accumulate | Images per update |
|---|---|---|---|---|
| 1 | 2 | 2 | 4 | 8 |
| 2 | 4 | 2 | 2 | 8 |
| 2 | 8 | 4 | 1 | 8 |
| 2 | 16 | 8 | 1 | 16 |
| 2 | 8 | 4 | 2 | 16 |

The default accumulation targets eight images per optimizer update, with a
minimum of one pass. Each epoch drops the shuffled tail if it cannot fill
a global batch. The final accumulation window can be shorter.

To resume an existing run after its previous process has stopped, point
`--save-dir` at the folder containing `last.pt` and add `--resume`.
For example, on a machine with the current run and both GPUs available:

```sh
python distill_v2.py --arch resnet18 --device 0 1 --batch-size 8 --accumulate 1 --resume --save-dir runs/distillation_resnet18_kl035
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
