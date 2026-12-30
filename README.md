# NMS-free detection and satellite distillation

Run `distill_v2.py` to train a student backbone and FPN against DINOv3 SAT.
This guide uses ResNet-18. Pass `--arch resnet18` explicitly because the CLI
defaults to ConvNeXt-Tiny.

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

Copy the contents of a transfer folder into the repository root. Copy
the two datasets separately. The resulting layout for the default paths is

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
selected root. Validation uses a fixed sample of 32 ShipRS images. Keep the
original validation list and filenames. Labels are not required.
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

## Check and resume on two GPUs

Run from the repository root. The first command checks data, model weights,
and one optimizer step in memory. It does not write training outputs.
Use `--device 0` on a single GPU.

```sh
python distill_v2.py --arch resnet18 --device 0 1 --save-dir runs/distillation_resnet18_kl035 --resume --check
python distill_v2.py --arch resnet18 --device 0 1 --save-dir runs/distillation_resnet18_kl035 --resume
```

Resume restores model, optimizer, AMP scaler and best score at an epoch
boundary. Use a separate copy of the output folder on each machine.
Do not run two trainers against the same output folder.
For a fresh run, choose an unused directory and omit `--resume`.

```sh
python distill_v2.py --arch resnet18 --device 0 1 --save-dir runs/resnet18_new
```

See [multi-GPU training](MULTI_GPU.md) for effective batch sizes and detector commands.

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
