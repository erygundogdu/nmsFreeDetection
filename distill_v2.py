"""Two-stage distillation at the encoder and decoder stride-8 outputs."""
import argparse
import csv
import random
import time
from pathlib import Path

import yaml
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from PIL import Image
from torchvision.transforms.functional import to_tensor, normalize

import parallel_train as parallel
from dataloader import DIORDataset, letterbox
from backbone import Backbone
from distill import (DEFAULT_DATA, DINO_STUDENT, SAT_TEACHER, Teacher,
                     load_dino_model, load_dino_student, teacher_input)
from neck import FPN
from resnet_arch import ResNet18Backbone

WEIGHTS = dict(p3_gram=1., p3_cos=.25, n3_gram=1., n3_cos=1., cross=.5, retrieval_kl=.35)
ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / 'weights'
VAL_IMAGES = 128


class DualStudent(nn.Module):
    def __init__(self, arch='convnext', weights_dir=DEFAULT_WEIGHTS, pretrained=True):
        super().__init__()
        if arch == 'resnet18':
            path = weights_dir / 'resnet18-f37072fd.pth'
            self.backbone = ResNet18Backbone(pretrained, path if pretrained and path.is_file() else None)
            self.initial_weights = self.backbone.initial_weights
        elif arch == 'convnext':
            self.backbone = load_dino_student(weights_dir / 'convnext') if pretrained else Backbone(False)
            self.initial_weights = DINO_STUDENT
        else:
            raise ValueError(f'Unknown student architecture: {arch}')
        self.neck = FPN(self.backbone.out_channels, 128)
        self.encoder_proj = nn.Conv2d(self.backbone.out_channels[0], 1024, 1)
        self.decoder_proj = nn.Conv2d(128, 1024, 1)
        for proj in (self.encoder_proj, self.decoder_proj):
            nn.init.xavier_uniform_(proj.weight)
            nn.init.zeros_(proj.bias)

    def forward(self, x):
        if isinstance(self.backbone, ResNet18Backbone):
            p3, pyramid = self.backbone(x, return_pre_activation=True)
        else:
            pyramid = self.backbone(x)
            p3 = pyramid[0]
        n3 = self.neck(pyramid)[0]
        return p3, n3, self.encoder_proj(p3), self.decoder_proj(n3)


def unit(x):
    return F.normalize(x.float().flatten(2), dim=1)


def sample_positions(batch, tokens, device, generator):
    if batch == 2:
        # Preserve historical validation samples and RNG order.
        def draw(count):
            return torch.randperm(tokens, device=device, generator=generator)[:count]
        return torch.stack((draw(512), draw(512))), torch.stack((draw(128), draw(128)))
    # Independent sampling without replacement for each image and objective.
    def draw_rows(count):
        keys = torch.rand(batch, tokens, device=device, generator=generator)
        return keys.topk(min(count, tokens), dim=1, sorted=False).indices
    return draw_rows(512), draw_rows(128)


def gather_positions(x, indices):
    return x.gather(2, indices[:, None].expand(-1, x.size(1), -1))


def pair_terms(outputs, patch, generator=None):
    p3, n3, p_proj, n_proj = outputs
    t = unit(patch)
    n = unit(n3)
    batch, _, tokens = t.shape
    assert p3.shape[-2:] == n3.shape[-2:] == patch.shape[-2:]
    positions, queries = sample_positions(batch, tokens, t.device, generator)

    def energy(x, y):
        # Reduce each adjacent pair separately before clamping roundoff.
        return torch.bmm(x, y.mT).square().reshape(batch // 2, -1).sum(1)

    teacher_energy = energy(t, t)

    def gram(s):
        value = energy(s, s) + teacher_energy - 2 * energy(s, t)
        return value.clamp_min(0).mean() / (2 * tokens**2)

    def direct(normalized):
        return 1 - (normalized * t).sum(1).mean()

    def pairs(v):
        sampled = gather_positions(v, positions)
        return torch.bmm(sampled[::2].mT, sampled[1::2])

    decoded = unit(n_proj)
    # Swap only the small query tensors so each destination receives
    # queries from its partner, in both directions.
    q = gather_positions(t.detach(), queries)
    q = q.unflatten(0, (-1, 2)).flip(1).flatten(0, 1).mT

    def logits(features):
        return F.log_softmax(torch.bmm(q, features) / .05, dim=-1)

    kl = F.kl_div(logits(decoded), logits(t.detach()), log_target=True,
                  reduction='batchmean') / q.size(1)
    return dict(p3_gram=gram(unit(p3)), p3_cos=direct(unit(p_proj)),
                n3_gram=gram(n), n3_cos=direct(decoded),
                cross=F.mse_loss(pairs(n), pairs(t)), retrieval_kl=kl)


def objective(outputs, patch, generator=None):
    batch = patch.size(0)
    if not batch or batch % 2 or any(x.size(0) != batch for x in outputs):
        raise ValueError('Teacher and student must have matching batches of complete image pairs.')
    terms = pair_terms(outputs, patch, generator)
    loss = sum(terms[k] * w for k, w in WEIGHTS.items())
    if not torch.isfinite(loss):
        raise FloatingPointError(str(terms))
    return loss, {k: v.item() for k, v in terms.items()} | {"total": loss.item()}


def inputs(images):
    return normalize(images, (.485, .456, .406), (.229, .224, .225))


def forward_batch(teacher, student, images, generator=None):
    with torch.amp.autocast('cuda', dtype=torch.float16):
        target = teacher(teacher_input(images, 1600))['patch']
        outputs = student(inputs(images))
    return objective(outputs, target, generator)


class PairLoss(nn.Module):
    """Keep both images and all spatial logits local to one DataParallel replica."""
    def __init__(self, teacher, student):
        super().__init__()
        self.teacher = teacher
        self.student = student

    def forward(self, images):
        loss, metrics = forward_batch(self.teacher, self.student, images)
        return loss[None], loss.new_tensor([metrics[k] for k in (*WEIGHTS, 'total')])[None]


def train_batch(teacher, model, images):
    if isinstance(model, nn.DataParallel):
        losses, metrics = model(images)
        return losses.mean(), dict(zip([*WEIGHTS, 'total'], metrics.mean(0).tolist()))
    return forward_batch(teacher, model, images)


def configure_optimizer(optimizer, backbone_lr=None, neck_lr=None, weight_decay=None):
    # Apply explicit overrides after restoring AdamW moments and step counters.
    for index, group in enumerate(optimizer.param_groups):
        lr = backbone_lr if index == 0 else neck_lr
        if lr is not None:
            group['lr'] = lr
        if weight_decay is not None:
            group['weight_decay'] = weight_decay


def set_phase(student, optimizer, frozen):
    student.train()
    student.backbone.requires_grad_(not frozen)
    student.backbone.train(not frozen)
    backbone = optimizer.param_groups[0]
    if frozen:
        backbone.setdefault('unfrozen_lr', backbone['lr'])
        backbone['lr'] = 0.
    elif 'unfrozen_lr' in backbone:
        backbone['lr'] = backbone.pop('unfrozen_lr')


def memory():
    free, _ = torch.cuda.mem_get_info()
    return dict(peak_gib=torch.cuda.max_memory_allocated()/2**30,
                reserved_gib=torch.cuda.max_memory_reserved()/2**30, free_gib=free/2**30)


def update(student, optimizer, scaler):
    scaler.unscale_(optimizer)
    norm = nn.utils.clip_grad_norm_(student.parameters(), 10.)
    prev = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return scaler.get_scale() >= prev, norm.item()


def smoke(teacher, student, optimizer, scaler, data):
    # Exercise both phases in a separate process, including AdamW state allocation.
    images = torch.stack([data[1], data[7]]).cuda()
    for frozen in (True, False):
        set_phase(student, optimizer, frozen)
        torch.cuda.reset_peak_memory_stats()
        for step in range(2):
            loss, metrics = forward_batch(teacher, student, images)
            scaler.scale(loss).backward()
            for name, mod in student.named_children():
                grads = [p.grad for p in mod.parameters()]
                if frozen and name == 'backbone':
                    assert all(g is None for g in grads)
                else:
                    assert all(g is not None for g in grads), name
                    assert any(g.abs().max().item() > 0 for g in grads), name
            success, norm = update(student, optimizer, scaler)
            parallel.log('frozen', frozen, 'step', step, metrics, 'grad', norm, memory(), flush=True)
            assert success and np.isfinite(norm)
    assert all(p.grad is None for p in teacher.parameters())


def build(arch='convnext', weights_dir=DEFAULT_WEIGHTS, pretrained=True):
    teacher = Teacher(load_dino_model(SAT_TEACHER, weights_dir / 'teacher')).cuda().eval()
    student = DualStudent(arch, weights_dir, pretrained).cuda()
    optimizer = torch.optim.AdamW([
        {'params': student.backbone.parameters(), 'lr': 1e-5},
        {'params': student.neck.parameters()},
        {'params': student.encoder_proj.parameters()},
        {'params': student.decoder_proj.parameters()},
    ], lr=1e-4, weight_decay=.01)
    return teacher, student, optimizer, torch.amp.GradScaler('cuda', init_scale=128.)


def setup(data=DEFAULT_DATA):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    return DIORDataset(data, 800)


def validation_paths(folder=None):
    folder = folder or DEFAULT_DATA.parent / 'ShipRSImageNet_V1.1'
    for root in (folder, folder/'VOC_Format', folder/'dataset/ShipRSImageNet/VOC_Format'):
        manifest = root / 'ImageSets/val.txt'
        if manifest.is_file():
            break
    else:
        raise FileNotFoundError(f'No ImageSets/val.txt under {folder}. Set --val-data to VOC_Format.')
    names = [s.strip() for s in manifest.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    names = list(dict.fromkeys(names))
    if len(names) < VAL_IMAGES:
        raise ValueError(f'{manifest} must list at least {VAL_IMAGES} distinct validation images.')
    # Preserve the original 16 pairs even if random.sample changes its strategy at larger k.
    rng = random.Random(42)
    original = rng.sample(names, 32)
    used = set(original)
    extra = rng.sample([s for s in names if s not in used], VAL_IMAGES - len(original))
    paths = [root/'JPEGImages'/s for s in original + extra]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f'Missing validation image: {path}')
    return paths


def read_image(path):
    with Image.open(path) as src:
        image, _ = letterbox(src.convert('RGB'), None, 800)
    return image


@torch.no_grad()
def evaluate(teacher, student, paths):
    student.eval()
    generator = torch.Generator(device=next(student.parameters()).device).manual_seed(42)
    totals = {}
    for i in range(0, len(paths), 2):
        images = torch.stack([to_tensor(read_image(p)) for p in paths[i:i+2]]).cuda()
        _, metrics = forward_batch(teacher, student, images, generator)
        for k, v in metrics.items():
            totals[k] = totals.get(k, 0.) + v * 2 / len(paths)
    return totals


@torch.inference_mode()
def save_maps(teacher, student, folder, epoch, data=DEFAULT_DATA):
    from feature_maps import cosine_map, render
    try:
        import feature_maps_local as probe_config
    except ModuleNotFoundError as exc:
        if exc.name != 'feature_maps_local':
            raise
        import feature_maps as probe_config
    zoom_groups = getattr(probe_config, 'ZOOM_GROUPS', ())
    student.eval()
    dest = folder/'feature_maps'/f'epoch_{epoch:03d}'
    dest.mkdir(parents=True, exist_ok=True)
    groups = {}
    for group, path, xy in probe_config.probes(data):
        image = read_image(path)
        x = to_tensor(image)[None].cuda()
        with torch.amp.autocast('cuda', dtype=torch.float16):
            ref = teacher(teacher_input(x, 1600))['patch']
            p3, n3, _, decoded = student(inputs(x))
        maps = [cosine_map(f, xy) for f in (ref, p3, n3, decoded)]
        groups.setdefault(group, []).append((path.stem, image, xy, maps))
        torch.save(dict(xy=xy, P3=p3[0].cpu(), N3=n3[0].cpu(), teacher_cosine=maps[0]),
                   dest/f'{group}_{path.stem}.pt')
    for name, samples in groups.items():
        for zoom in ([False, True] if name in zoom_groups else [False]):
            path = dest/(name + ('_zoom' if zoom else '') + '.png')
            render(samples, path, epoch, zoom, labels=('Teacher','P3','N3','N3 projected'))


def record(path, **row):
    with path.open('a', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def save_atomic(obj, path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def refresh_validation(folder, teacher, student, last, val):
    """Re-score saved candidates on the same ordered pairs before comparing totals."""
    names = [p.name for p in val]
    candidates = [last]
    if (folder/'best.pt').is_file():
        previous = torch.load(folder/'best.pt', map_location='cpu', weights_only=True)
        if previous['epoch'] != last['epoch']:
            candidates.insert(0, previous)
    for candidate in candidates:
        student.load_state_dict(candidate['student'])
        scores = evaluate(teacher, student, val)
        if candidate.get('weights') != WEIGHTS:
            candidate['train'] = None
        candidate.update(validation=scores, validation_files=names, weights=WEIGHTS)
    return save_baseline(folder, student, candidates)


def save_baseline(folder, student, candidates):
    """Keep the latest optimizer state for resume even when an earlier model wins."""
    last = candidates[-1]
    count = len(last['validation_files'])
    for candidate in candidates:
        scores = candidate['validation']
        record(folder/f'validation_{count}.csv', epoch=candidate['epoch'], **scores)
        parallel.log(f"Re-scored epoch {candidate['epoch']} on {count} images", scores, flush=True)
    winner = min(candidates, key=lambda c: c['validation']['total'])
    last['best'] = winner['best'] = winner['validation']['total']
    student.load_state_dict(winner['student'])
    save_atomic(winner, folder/'best.pt')
    save_atomic(student.backbone.state_dict(), folder/'backbone_best.pth')
    save_atomic(student.neck.state_dict(), folder/'neck_best.pth')
    student.load_state_dict(last['student'])
    save_atomic(last, folder/'last.pt')
    return last['best']


def batch_config(world, batch_size=None, accumulate=None):
    global_batch = 2 * world if batch_size is None else batch_size
    if global_batch < 1 or global_batch % (2 * world):
        raise ValueError(f'--batch-size must be a positive multiple of {2 * world} '
                         f'for {world} GPU(s) so each GPU gets complete image pairs.')
    if accumulate is None:
        accumulate = max(1, round(8 / global_batch))
    if accumulate < 1:
        raise ValueError('--accumulate must be positive')
    return global_batch, accumulate


def train(folder, resume, arch='convnext', accumulate=None, *, data=DEFAULT_DATA,
          val_data=None, weights_dir=DEFAULT_WEIGHTS, check=False, batch_size=None,
          epochs=20, workers=2, backbone_lr=None, neck_lr=None, weight_decay=None):
    world = parallel.gpu_count()
    rank = parallel.rank()
    global_batch, accumulate = batch_config(world, batch_size, accumulate)
    per_gpu = global_batch // world
    if resume and not (folder/'last.pt').is_file():
        raise FileNotFoundError(f'--resume requires {folder / "last.pt"}')
    if not check and not resume and any((folder/name).exists() for name in ('metrics.csv', 'last.pt', 'best.pt')):
        raise FileExistsError(f"Existing run in {folder}. Use --resume or a different --save-dir.")
    if not data.is_dir():
        raise FileNotFoundError(f'Missing DIOR directory {data}. Set --data to YOLODIOR-R.')
    dataset = setup(data)
    if len(dataset) < global_batch:
        raise ValueError(f'Need at least {global_batch} training images for this batch size.')
    val = validation_paths(val_data or data.parent / 'ShipRSImageNet_V1.1')
    val_names = [p.name for p in val]
    parallel.log('Validation:', val[0].parent, '| Local weights:', weights_dir)
    if rank == 0 and not check:
        folder.mkdir(parents=True, exist_ok=True)
        (folder/'validation_files.txt').write_text('\n'.join(map(str,val)))
    # Let one process populate pretrained caches before the other ranks read them.
    if rank != 0:
        parallel.barrier()
    teacher, student, optimizer, scaler = build(arch, weights_dir, pretrained=not resume)
    if rank == 0:
        parallel.barrier()
    start_epoch, best = 1, float('inf')
    if resume:
        ck = torch.load(folder/'last.pt', map_location='cpu', weights_only=True)
        if ck.get('arch', 'convnext') != arch:
            raise ValueError('Checkpoint architecture does not match --arch')
        student.load_state_dict(ck['student'])
        optimizer.load_state_dict(ck['optimizer'])
        scaler.load_state_dict(ck['scaler'])
        start_epoch, best = ck['epoch']+1, ck['best']
        parallel.log(f"Resumed epoch {ck['epoch']} with optimizer and AMP scaler", flush=True)
        if not check and rank == 0 and (ck.get('weights') != WEIGHTS or ck.get('validation_files') != val_names):
            if ck.get('weights') != WEIGHTS and (folder/'metrics.csv').exists():
                raise ValueError('Loss changed. Copy last.pt to a fresh --save-dir before resuming.')
            best = refresh_validation(folder, teacher, student, ck, val)
        del ck
    configure_optimizer(optimizer, backbone_lr, neck_lr, weight_decay)
    parallel.log('AdamW (backbone, neck, encoder_proj, decoder_proj) lr:',
                 [g['lr'] for g in optimizer.param_groups], 'weight decay:',
                 [g['weight_decay'] for g in optimizer.param_groups])
    if resume or world > 1:
        seed = 42 + start_epoch + rank
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
    # Cross-image objectives always operate on a complete local pair.
    sampler = parallel.sampler(dataset, seed=42, drop_last=True)
    loader = DataLoader(dataset, batch_size=per_gpu * parallel.local_replicas(), shuffle=sampler is None, sampler=sampler,
                        drop_last=True, pin_memory=True, num_workers=workers, persistent_workers=workers > 0,
                        multiprocessing_context=parallel.loader_context(workers))
    train_model = parallel.wrap(PairLoss(teacher, student) if parallel.local_replicas() > 1 else student)
    parallel.log('Student', arch, student.initial_weights, 'Teacher', SAT_TEACHER)
    parallel.log(f'{epochs} epochs | {world} GPU(s) x {per_gpu} images x {accumulate} passes = '
          f'{global_batch * accumulate} images/update | 800 -> 1600 | ShipRS val {len(val)}', WEIGHTS)
    if check:
        for path in val:
            read_image(path)
        set_phase(student, optimizer, False)
        images = next(iter(loader)).cuda()
        loss, metrics = train_batch(teacher, train_model, images)
        scaler.scale(loss).backward()
        success, norm = update(student, optimizer, scaler)
        if not success or not np.isfinite(norm):
            raise FloatingPointError('Check failed: optimizer step skipped or non-finite gradient.')
        parallel.log('Check passed. No training files written.', parallel.mean_metrics(metrics, images.device),
                     memory())
        return
    if rank == 0 and start_epoch == 1:
        save_maps(teacher, student, folder, 0, data)
    parallel.barrier()
    for epoch in range(start_epoch, epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        frozen = False
        set_phase(student, optimizer, frozen)
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        start = time.monotonic()
        totals = {}
        updates = skipped = 0
        norm = 0.0
        parallel.log(f'Epoch {epoch}/{epochs} | frozen={frozen} | backbone lr={optimizer.param_groups[0]["lr"]} | neck/proj lr={optimizer.param_groups[1]["lr"]}')
        probe = next(student.backbone.parameters())
        initial = probe.detach().clone() if epoch == 1 else None
        for step, images in enumerate(loader, 1):
            if (step-1) % accumulate == 0:
                window = min(accumulate, len(loader)-step+1)
            do_update = step % accumulate == 0 or step == len(loader)
            with parallel.accumulate(train_model, do_update):
                loss, metrics = train_batch(teacher, train_model, images.cuda(non_blocking=True))
                scaler.scale(loss / window).backward()
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.) + value
            if do_update:
                success, norm = update(student, optimizer, scaler)
                if success and initial is not None:
                    delta = (probe.detach() - initial).abs().max().item()
                    parallel.log(f'First backbone update: max weight change={delta:.6g}', flush=True)
                    initial = None
                updates += int(success)
                skipped += int(not success)
            if step in (accumulate, 3 * accumulate) or step % 50 == 0 or step == len(loader):
                stats = parallel.mean_metrics({k:v/step for k,v in totals.items()}, probe.device)
                if rank != 0:
                    continue
                mem = memory()
                speed = global_batch*step/(time.monotonic()-start)
                record(folder/'metrics.csv', epoch=epoch, images=global_batch*step, updates=updates,
                       amp_skips=skipped, frozen=frozen, backbone_lr=optimizer.param_groups[0]['lr'],
                       **stats, grad_norm=norm, img_s=speed, **mem)
                parallel.log(f'{epoch:02d} {global_batch*step:5}/{global_batch*len(loader)} updates={updates} skips={skipped} '
                      + ' '.join(f'{k}={v:.5f}' for k,v in stats.items())
                      + f' {speed:.2f} img/s peak={mem["peak_gib"]:.2f} free={mem["free_gib"]:.2f} GiB')
        if not updates:
            raise FloatingPointError('All optimizer updates skipped')
        if rank != 0:
            parallel.barrier()
            continue
        validation = evaluate(teacher, student, val)
        record(folder/f'validation_{len(val)}.csv', epoch=epoch, **validation)
        improved = validation['total'] < best
        best = min(best, validation['total'])
        ck = dict(epoch=epoch, student=student.state_dict(), optimizer=optimizer.state_dict(),
                  scaler=scaler.state_dict(), best=best, validation=validation, validation_files=val_names, train=stats,
                  weights=WEIGHTS, teacher=SAT_TEACHER, initial=student.initial_weights, arch=arch,
                  batch_size=global_batch, accumulate=accumulate, gpu_count=world)
        save_atomic(ck, folder/'last.pt')
        if improved:
            save_atomic(ck, folder/'best.pt')
            save_atomic(student.backbone.state_dict(), folder/'backbone_best.pth')
            save_atomic(student.neck.state_dict(), folder/'neck_best.pth')
        parallel.log(f'Epoch {epoch} validation {validation} best={best:.6f}')
        if epoch == 2 or epoch % 5 == 0:
            save_atomic(dict(backbone=student.backbone.state_dict(),neck=student.neck.state_dict()),
                        folder/f'pyramid_{epoch:03d}.pt')
            save_maps(teacher, student, folder, epoch, data)
        parallel.barrier()


def main(args):
    default_dir = 'distillation_resnet18' if args.arch == 'resnet18' else 'distillation_v2'
    local_data = ROOT / 'data' / 'YOLODIOR-R'
    data = args.data or (local_data if local_data.is_dir() else DEFAULT_DATA)
    train(args.save_dir or Path('runs') / default_dir, args.resume, args.arch, args.accumulate,
          data=data, val_data=args.val_data, weights_dir=args.weights_dir, check=args.check,
          batch_size=args.batch_size, epochs=args.epochs, workers=args.workers,
          backbone_lr=args.backbone_lr, neck_lr=args.neck_lr, weight_decay=args.weight_decay)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--config', type=Path, help='YAML training defaults')
    config, _ = parser.parse_known_args(argv)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--backbone-lr', type=float)
    parser.add_argument('--neck-lr', type=float, help='LR for neck and both projections')
    parser.add_argument('--weight-decay', type=float)
    parser.add_argument('--arch', choices=('convnext', 'resnet18'), default='convnext')
    parser.add_argument('--save-dir', type=Path)
    parser.add_argument('--resume', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--data', type=Path, help='DIOR root with train/images, val/images and test/images')
    parser.add_argument('--val-data', type=Path, help='ShipRSImageNet_V1.1 root or VOC_Format directory')
    parser.add_argument('--weights-dir', type=Path, default=DEFAULT_WEIGHTS, help='Portable model directory')
    parser.add_argument('--check', action='store_true', help='Run one optimizer step in memory without saving')
    parallel.add_device_argument(parser)
    parser.add_argument('--batch-size', type=int, help='Global images per forward, even per GPU (default 2 per GPU)')
    parser.add_argument('--accumulate', type=int, help='Steps per update (default targets 8 images globally)')
    if config.config:
        try:
            defaults = yaml.safe_load(config.config.read_text(encoding='utf-8'))
        except (OSError, yaml.YAMLError) as exc:
            parser.error(str(exc))
        if not isinstance(defaults, dict):
            parser.error('Expected a YAML mapping')
        allowed = set(vars(parser.parse_args([]))) - {'config', 'check'}
        for key, value in defaults.items():
            if key not in allowed:
                parser.error(f'Unknown config key: {key}')
            if key in ('data', 'val_data', 'weights_dir', 'save_dir'):
                if not isinstance(value, str) or not value.strip():
                    parser.error(f'Invalid path for {key}')
                defaults[key] = ROOT / value
            elif key == 'device':
                if not isinstance(value, list) or not value or any(type(i) is not int or i < 0 for i in value):
                    parser.error('device must be a list of GPU indices')
                defaults[key] = list(map(str, value))
            elif key == 'resume':
                if not isinstance(value, bool):
                    parser.error('resume must be true or false')
            elif key == 'arch':
                if value not in ('resnet18', 'convnext'):
                    parser.error('Invalid arch')
            elif key in ('backbone_lr', 'neck_lr', 'weight_decay'):
                if type(value) not in (int, float, str):
                    parser.error(f'Invalid number for {key}')
            elif type(value) is not int:
                parser.error(f'Expected integer for {key}')
        parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.workers < 0:
        parser.error('epochs must be positive and workers nonnegative')
    for key in ('backbone_lr', 'neck_lr', 'weight_decay'):
        value = getattr(args, key)
        if value is not None and (not np.isfinite(value) or value < 0):
            parser.error(f'{key} must be finite and nonnegative')
    return args


if __name__ == '__main__':
    parallel.launch(main, parse_args())
