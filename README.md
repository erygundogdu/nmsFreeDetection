# NMS-free detection and satellite distillation

Run `distill_v2.py` to train a student backbone and FPN against DINOv3 SAT.
This guide uses ResNet-18. Pass `--arch resnet18` explicitly because the CLI
defaults to ConvNeXt-Tiny.

[Jump to the two-GPU distillation commands](#two-gpu-distillation-commands)

## Install on Windows or Linux

Use Python 3.10 and an NVIDIA driver compatible with your PyTorch build.
The commands below use the [PyTorch CUDA 12.8 wheels](https://pytorch.org/get-started/previous-versions/).

```sh
git clone https://github.com/erygundogdu/nmsFreeDetection.git
cd nmsFreeDetection
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell,
`.venv\Scripts\activate.bat` in cmd, or `source .venv/bin/activate` in Bash.

```sh
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
```

## Copy the data and weights

Copy the contents of the transfer folder into the repository root. If the
folder already contains `data/`, copy it alongside `weights/` and `runs/`.
Otherwise copy the two datasets separately. The resulting layout for the default paths is

```text
nmsFreeDetection/
  distill_v2.py
  data/
    YOLODIOR-R/
      train/images/
      val/images/
      test/images/
    ShipRSImageNet_V1.1/dataset/ShipRSImageNet/VOC_Format/
      ImageSets/val.txt
      JPEGImages/
  weights/
    teacher/
      config.json
      model.safetensors
    resnet18-f37072fd.pth
    convnext/                     # optional for ConvNeXt initialization
      config.json
      model.safetensors
  runs/distillation_resnet18_kl035/
    last.pt                       # required for resume
    best.pt
```

The unlabeled DIOR loader reads all split image directories under the
selected root. Validation uses 128 fixed ShipRS images (64 pairs). Keep the
original validation list and filenames. Labels are not required.
If you copied the older 32-image transfer, update the ShipRS folder before
resuming. The original 16 pairs stay in order and 48 new pairs follow them.
When a checkpoint has no matching validation list, the first resume re-scores
the available best and last checkpoints before selecting the best score.
New scores go to `validation_128.csv` in the run directory. Older scores in
`validation.csv` are left untouched.
The previous sibling dataset layout remains a fallback when `data/YOLODIOR-R`
is absent.

To keep the data on an external drive, append the following arguments to
both the check and training commands. Replace the example paths as needed.
`--val-data` also accepts the directory containing `ImageSets` and `JPEGImages`.

```text
--data "D:/datasets/YOLODIOR-R" --val-data "D:/datasets/ShipRSImageNet_V1.1"
```

Use `--weights-dir "D:/transfer/weights"` to select another model folder.
The script first looks for local DINOv3 files, then in the Hugging Face cache.
For a missing model, sign in with `hf auth login` using an account with
[teacher access](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m)
or [ConvNeXt access](https://huggingface.co/facebook/dinov3-convnext-tiny-pretrain-lvd1689m)
and the script will attempt to download it. Fresh ResNet runs can download
the ImageNet weights via torchvision. Resume loads the student directly from
`last.pt`. With the copied files, model loading works offline.

## Two-GPU distillation commands

After installation and file transfer, run these commands from the repository root.
The first checks the dataset, weights and one optimizer step without writing
training outputs. The second resumes the run. Copy one command at a time.

### Check the transferred checkpoint

```sh
python distill_v2.py --arch resnet18 --device 0 1 --batch-size 8 --accumulate 1 --save-dir runs/distillation_resnet18_kl035 --resume --check
```

### Resume training with four images per GPU

```sh
python distill_v2.py --arch resnet18 --device 0 1 --batch-size 8 --accumulate 1 --save-dir runs/distillation_resnet18_kl035 --resume
```

### Larger batch with eight images per GPU

Run this instead of the batch 8 training command if there is enough memory.
Append `--check` first to test memory usage. This doubles the effective
batch and approximately halves optimizer updates per epoch.

```sh
python distill_v2.py --arch resnet18 --device 0 1 --batch-size 16 --accumulate 1 --save-dir runs/distillation_resnet18_kl035 --resume
```

### Start a new ResNet run

```sh
python distill_v2.py --arch resnet18 --device 0 1 --batch-size 8 --accumulate 1 --save-dir runs/resnet18_new
```

`--batch-size` counts all images in one forward pass across all GPUs.
Each GPU must receive an even number of images. On two GPUs, choose a
multiple of four. If memory is limited, use `--batch-size 4 --accumulate 2`
to keep eight images per optimizer update. Use `--device 0` on a single GPU.

Resume restores model, optimizer, AMP scaler and best score at an epoch
boundary. Use a separate copy of the output folder on each machine.
Do not run two trainers against the same output folder.
See [multi-GPU training](MULTI_GPU.md) for more examples.

## Prepare another disk transfer

On the source machine with cached models, use a new destination directory.
The command copies actual model files and run checkpoints. It excludes
datasets, authentication files and logs. Omit `--include-convnext` for
ResNet alone, or omit `--run` for fresh training.

```sh
python prepare_transfer.py runs/transfer_new --run runs/distillation_resnet18_kl035 --include-convnext
```

Keep the weights on your own machines and follow the
[DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).

## Portable ResNet-18 resume

With the transferred data, weights and epoch 11 run in the layout above,
run these commands from the repository root on a CUDA machine.

```bash
python distill_v2.py --config configs/resnet18.yaml --check
python distill_v2.py --config configs/resnet18.yaml
```

YAML paths resolve from the repository root. CLI flags override YAML values.
The preset uses one GPU, global batch 64, AdamW learning rates 0.00002
(backbone) and 0.0002 (neck and projections), and weight decay 0.01.
Explicit optimizer settings override checkpoint values while keeping AdamW
moments and step counters. Omit these keys to keep checkpoint settings.
Epochs specifies the total including completed epochs.

For smaller GPUs try `--batch-size 8 --accumulate 8` to keep 64 images per
full update. BatchNorm still sees smaller batches. For two GPUs use
`--device 0 1`. Each GPU needs an even number of images per forward.
Use `--workers 0` to disable loader subprocesses. For a new run add
`--no-resume --save-dir runs/new_resnet18`.
