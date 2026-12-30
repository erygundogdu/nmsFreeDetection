"""Run with python -m unittest discover -s tests -p test_parallel_train.py."""
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import torch.multiprocessing as mp

import parallel_train as parallel


def worker(args):
    from distill_v2 import objective
    torch.set_num_threads(1)
    rank = parallel.rank()
    torch.manual_seed(42 + rank)
    sampler = parallel.sampler(range(18), seed=42, drop_last=True)
    sampler.set_epoch(1)
    indices = list(sampler)
    sampler.set_epoch(2)
    assert list(sampler) != indices
    net = torch.nn.Conv2d(3, 24, 1)
    model = parallel.wrap(net)
    optimizer = torch.optim.SGD(net.parameters(), lr=.01)
    initial = net.weight.detach().clone()
    for step in range(2):
        with parallel.accumulate(model, update=step == 1):
            features = model(torch.randn(2, 3, 4, 4)).chunk(4, dim=1)
            loss, _ = objective(features, torch.randn(2, 6, 4, 4))
            (loss / 2).backward()
    optimizer.step()
    assert not torch.equal(initial, net.weight)
    assert parallel.mean_metrics({'rank': rank}, args.device) == {'rank': .5}
    torch.save((indices, net.state_dict()), Path(args.folder) / f'{rank}.pt')
    parallel.barrier()


class ParallelTest(unittest.TestCase):
    def test_batch_config(self):
        from distill_v2 import batch_config
        self.assertEqual(batch_config(1), (2, 4))
        self.assertEqual(batch_config(2), (4, 2))
        self.assertEqual(batch_config(2, 8), (8, 1))
        self.assertEqual(batch_config(2, 16, 2), (16, 2))
        for size in (0, 2, 6, 9):
            with self.assertRaises(ValueError):
                batch_config(2, size)

    def test_large_batch_matches_separate_pairs(self):
        from distill_v2 import objective
        torch.manual_seed(7)
        outputs = [torch.randn(8, c, 4, 4, requires_grad=True) for c in (3, 3, 6, 6)]
        teacher = torch.randn(8, 6, 4, 4)
        generator = torch.Generator().manual_seed(13)
        loss, metrics = objective(outputs, teacher, generator)
        grads = torch.autograd.grad(loss, outputs)
        generator.manual_seed(13)
        separate = [objective([x[i:i+2] for x in outputs], teacher[i:i+2], generator)
                    for i in range(0, 8, 2)]
        reference = torch.stack([v for v, _ in separate]).mean()
        torch.testing.assert_close(loss, reference)
        torch.testing.assert_close(grads, torch.autograd.grad(reference, outputs))
        for name, value in metrics.items():
            self.assertAlmostEqual(value, sum(m[name] for _, m in separate) / 4, places=5)
        with self.assertRaises(ValueError):
            objective([x[:3] for x in outputs], teacher[:3])

    @patch('torch.cuda.device_count', return_value=2)
    def test_devices(self, count):
        for value in (['0', '1'], ['0,1'], ['cuda:0', 'cuda:1']):
            self.assertEqual(parallel.parse_devices(value), ['cuda:0', 'cuda:1'])
        self.assertEqual(parallel.parse_devices('cpu', True), ['cpu'])
        for value in (['0', 'cuda:0'], ['-1'], ['2'], ['cpu', '0']):
            with self.assertRaises(ValueError):
                parallel.parse_devices(value)

    @patch('torch.cuda.device_count', return_value=2)
    @patch('torch.cuda.set_device')
    @patch('torch.distributed.is_nccl_available', return_value=False)
    def test_local_launch(self, nccl, set_device, count):
        def check(args):
            self.assertEqual(args.device, 'cuda:1')
            self.assertEqual(parallel.gpu_count(), 2)
            self.assertEqual(parallel.local_replicas(), 2)
            with patch('torch.nn.DataParallel') as wrapper:
                model = torch.nn.Linear(2, 1)
                parallel.wrap(model)
                wrapper.assert_called_once_with(model, device_ids=[1, 0])
        parallel.launch(check, Namespace(device=['1', '0']))
        self.assertEqual(parallel.local_replicas(), 1)

    def test_pair_loss(self):
        import distill_v2 as v2

        class Student(torch.nn.Conv2d):
            def forward(self, x):
                return super().forward(x).chunk(4, dim=1)

        class Teacher(torch.nn.Module):
            def forward(self, x):
                return {'patch': torch.cat([x, x], dim=1)}

        teacher, student = Teacher(), Student(3, 24, 1)
        replica = v2.PairLoss(teacher, student)
        images = torch.randn(4, 3, 4, 4)
        with patch.object(v2, 'teacher_input', lambda x, size: x), \
             patch('torch.amp.autocast', return_value=nullcontext()):
            losses, metrics = zip(*(replica(pair) for pair in images.chunk(2)))
        loss = torch.cat(losses).mean()
        self.assertAlmostEqual(loss.item(), torch.cat(metrics).mean(0)[-1].item())
        loss.backward()
        self.assertTrue(student.weight.grad.isfinite().all())
        self.assertGreater(student.weight.grad.norm(), 0)

    def test_two_workers(self):
        try:
            torch.distributed.ProcessGroupGloo.create_default_device()
        except (RuntimeError, AttributeError) as exc:
            self.skipTest(f'No working Gloo transport: {exc}')
        with TemporaryDirectory() as folder:
            mp.spawn(parallel._worker, nprocs=2,
                     args=(['cpu', 'cpu'], 'gloo', str(Path(folder) / 'store'),
                           worker, Namespace(folder=folder)))
            (a, first), (b, second) = [
                torch.load(Path(folder) / f'{i}.pt', weights_only=True) for i in range(2)]
            self.assertEqual(sorted(a + b), list(range(18)))
            torch.testing.assert_close(first, second, rtol=0, atol=0)
            torch.nn.Conv2d(3, 24, 1).load_state_dict(first)
