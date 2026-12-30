import unittest
from contextlib import redirect_stderr
from io import StringIO
from tempfile import TemporaryDirectory
from pathlib import Path

import torch
import distill_v2 as v2


class TrainingConfig(unittest.TestCase):
    def test_overrides(self):
        args = v2.parse_args(['--config', str(v2.ROOT / 'configs/resnet18.yaml'),
                              '--batch-size', '16', '--device', '0', '1',
                              '--workers', '0', '--no-resume', '--check'])
        self.assertEqual(args.batch_size, 16)
        self.assertEqual(args.device, ['0', '1'])
        self.assertEqual(args.workers, 0)
        self.assertFalse(args.resume)
        self.assertTrue(args.check)
        self.assertTrue(args.data.is_absolute())
        self.assertIsNone(v2.parse_args([]).backbone_lr)

    def test_invalid_config(self):
        with TemporaryDirectory() as directory, redirect_stderr(StringIO()):
            config = Path(directory) / 'bad.yaml'
            for line in ('backbon_lr: 1', 'workers: -1', 'weight_decay: .nan'):
                config.write_text(line)
                with self.assertRaises(SystemExit):
                    v2.parse_args(['--config', str(config)])

    def test_resume(self):
        student = torch.nn.Module()
        student.backbone = torch.nn.Linear(1, 1)
        layers = [student.backbone] + [torch.nn.Linear(1, 1) for _ in range(3)]
        opt = torch.optim.AdamW([dict(params=m.parameters()) for m in layers])
        sum(m(torch.ones(1)).sum() for m in layers).backward()
        opt.step()
        opt.load_state_dict(opt.state_dict())
        v2.configure_optimizer(opt, 2e-5, 2e-4, 0.005)
        for frozen in (False, True, False):
            v2.set_phase(student, opt, frozen)
        self.assertEqual([g['lr'] for g in opt.param_groups], [2e-5] + [2e-4]*3)
        self.assertTrue(all(g['weight_decay'] == 0.005 for g in opt.param_groups))
        self.assertTrue(all(s['step'] == 1 for s in opt.state.values()))
