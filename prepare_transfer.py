"""Copy cached models and optionally a resumable run into a new portable folder."""
import argparse
import shutil
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from distill import SAT_TEACHER, DINO_STUDENT


def prepare(dest, run=None, include_convnext=False):
    files = {}
    for name, model in [('teacher', SAT_TEACHER), ('convnext', DINO_STUDENT)]:
        if name == 'convnext' and not include_convnext:
            continue
        for filename in ('config.json', 'model.safetensors'):
            files[Path('weights') / name / filename] = Path(
                hf_hub_download(model, filename, local_files_only=True))
    resnet = Path(torch.hub.get_dir()) / 'checkpoints/resnet18-f37072fd.pth'
    files[Path('weights') / resnet.name] = resnet
    if run:
        for name in ('last.pt', 'best.pt', 'backbone_best.pth', 'neck_best.pth'):
            if name == 'last.pt' or (run/name).is_file():
                files[Path('runs') / run.resolve().name / name] = run/name
    for src in files.values():
        if not src.is_file():
            raise FileNotFoundError(src)
    dest.mkdir(parents=True, exist_ok=False)
    for rel, src in files.items():
        path = dest / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, path)
        if path.suffix == '.pt':
            ck = torch.load(path, weights_only=True, map_location='cpu')
            print(rel, 'epoch', ck['epoch'], ck['arch'])
            del ck
    print('Copy the contents of', dest.resolve(), 'into a clean clone.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='New directory on a local or external drive')
    parser.add_argument('--run', type=Path, help='Include checkpoints from this run')
    parser.add_argument('--include-convnext', action='store_true')
    args = parser.parse_args()
    prepare(args.destination, args.run, args.include_convnext)
