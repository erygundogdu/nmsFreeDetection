import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import distill_v2 as v2


class ValidationTest(unittest.TestCase):
    def test_stable_extension(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'ImageSets').mkdir()
            (root / 'JPEGImages').mkdir()
            names = [f'{i:06}.bmp' for i in range(550)]
            manifest = root / 'ImageSets/val.txt'
            manifest.write_text('\n'.join(names))
            for name in names:
                (root / 'JPEGImages' / name).touch()
            selected = v2.validation_paths(root)
            self.assertEqual(len(set(selected)), 128)
            self.assertEqual(selected, v2.validation_paths(root))
            self.assertEqual([p.name for p in selected[:32]], random.Random(42).sample(names, 32))
            manifest.write_text('\n'.join(names[:127] + names[:1]))
            with self.assertRaisesRegex(ValueError, '128 distinct'):
                v2.validation_paths(root)

    def test_refresh_preserves_resume_state(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            student = torch.nn.ModuleDict({'backbone': torch.nn.Linear(1, 1),
                                           'neck': torch.nn.Linear(1, 1)})
            val = [Path(f'{n}.bmp') for n in range(128)]
            torch.save(dict(epoch=7, student=student.state_dict(), weights=v2.WEIGHTS),
                       folder/'best.pt')
            student.backbone.weight.data.fill_(2)
            last = dict(epoch=11, student=student.state_dict(), optimizer={'step': 99},
                        weights=v2.WEIGHTS)
            torch.save(last, folder/'last.pt')
            last = torch.load(folder/'last.pt', weights_only=True)
            with patch.object(v2, 'evaluate', side_effect=[{'total': .4}, {'total': .5}]):
                self.assertEqual(v2.refresh_validation(folder, None, student, last, val), .4)
            ck = torch.load(folder/'last.pt', weights_only=True)
            self.assertEqual(ck['epoch'], 11)
            self.assertEqual(ck['optimizer']['step'], 99)
            self.assertEqual(ck['validation_files'], [p.name for p in val])
            self.assertEqual(ck['best'], .4)
            self.assertEqual(student.backbone.weight.item(), 2.)
            self.assertEqual(torch.load(folder/'best.pt', weights_only=True)['epoch'], 7)
            self.assertTrue((folder/'validation_128.csv').is_file())
