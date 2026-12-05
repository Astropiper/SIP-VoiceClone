"""Regression cases for signed changes, padding and the control gradient."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.nn.functional import l1_loss


def load_module(name):
    path = Path(__file__).resolve().parents[1] / '研究记录/实验/短时变化四路-001' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


loss_module = load_module('loss_delta')
measure_module = load_module('measure_delta')
decision_module = load_module('decide_delta')


class DeltaObjectiveTest(unittest.TestCase):
    def test_sign_timing_and_padding(self):
        target = torch.tensor([[[2.], [4.], [2.], [4.]], [[1.], [0.], [0.], [0.]]])
        mask = torch.tensor([[True, True, True, True], [True, False, False, False]])
        flat = torch.tensor([[[3.], [3.], [3.], [3.]], [[1.], [90.], [-80.], [10.]]], requires_grad=True)
        reverse = torch.tensor([[[4.], [2.], [4.], [2.]], [[1.], [0.], [0.], [0.]]])
        self.assertEqual(float(loss_module.delta_objective(target, target, mask, 1.)[2]), 0.)
        self.assertEqual(float(loss_module.delta_objective(reverse, target, mask, 1.)[2]), 4.)
        total, mel, delta, frames, pairs = loss_module.delta_objective(flat, target, mask, 0.3)
        self.assertAlmostEqual(float(mel), 0.8)
        self.assertEqual((float(delta), frames, pairs), (2., 5, 3))
        self.assertAlmostEqual(float(total), 1.4, places=6)
        total.backward()
        self.assertEqual(flat.grad[~mask].abs().sum().item(), 0.)
        # This residual gradient is not just the original per-frame error.
        self.assertGreater(flat.grad[0, 1].abs().item(), 1 / frames)

    def test_zero_weight_matches_legacy_loss_and_gradient_exactly(self):
        g = torch.Generator().manual_seed(11)
        p = torch.rand(2, 7, 3, generator=g, requires_grad=True)
        target = torch.rand(2, 7, 3, generator=g)
        mask = torch.arange(7)[None, :] < torch.tensor([7, 3])[:, None]
        old = l1_loss(p, target, reduction='none').mean(dim=-1).masked_fill(~mask, 0).sum() / mask.sum()
        total, mel, delta, *_ = loss_module.delta_objective(p, target, mask, 0.)
        self.assertIs(total, mel)
        self.assertTrue(torch.equal(total, old))
        self.assertFalse(delta.requires_grad)
        grad, = torch.autograd.grad(total, p)
        old_grad, = torch.autograd.grad(old, p)
        self.assertTrue(torch.equal(old_grad, grad))

    def test_all_short_batch_has_no_change_target(self):
        values = torch.zeros(2, 1, 1)
        for weight in loss_module.WEIGHTS:
            with self.subTest(weight=weight), self.assertRaisesRegex(ValueError, 'No valid adjacent'):
                loss_module.delta_objective(values, values, torch.ones(2, 1, dtype=torch.bool), weight)


class DeltaMeasurementTest(unittest.TestCase):
    def test_all_lags_use_same_start_frames(self):
        target = torch.tensor([[0.], [1.], [3.], [6.], [10.], [15.]])
        predicted = target.clone()
        predicted[-1] = -15.
        measured = measure_module.lag_metrics(predicted, target)
        self.assertEqual(measured['1']['relative_mae'], 0.)
        self.assertEqual(measured['2']['relative_mae'], 0.)
        self.assertAlmostEqual(measured['4']['relative_mae'], 30 / 24)

    def test_static_target_has_no_relative_statistic(self):
        target = torch.ones(6, 1)
        with self.assertRaisesRegex(ValueError, 'Invalid difference statistic'):
            measure_module.lag_metrics(target, target)


class DeltaDecisionTest(unittest.TestCase):
    def test_fast_gain_cannot_offset_pause_or_local_regression(self):
        control = {'scenes': dict.fromkeys('abcd', 4.), 'relative_mae': {'1': .7, '2': .6, '4': .47},
                   'primary_db': 4., 'local_0002_db': 3.8, 'validation': [{'mel_loss': .45}],
                   'asr_edits': 4, 'speaker_median': .7, 'quiet_failed': []}
        candidate = {**control, 'scenes': dict.fromkeys('abcd', 3.8),
                     'relative_mae': {'1': .65, '2': .59, '4': .46}, 'primary_db': 3.8,
                     'local_0002_db': 3.75}
        self.assertTrue(all(decision_module.pair(candidate, control, control).values()))
        worse = {**candidate, 'local_0002_db': 3.9, 'quiet_failed': ['0002']}
        checks = decision_module.pair(worse, control, control)
        self.assertTrue(checks['fast_relative_gain_5pct_and_better_than_parent'])
        self.assertFalse(checks['local_0002_better'])
        self.assertFalse(checks['matched_word_speaker_pause_no_worse'])

    def test_copied_passing_decision_is_rejected(self):
        verified = {'action': 'extend', 'selected_weight': .3, 'arms': {'03': {'sha256': 'current'}}}
        copied = {**verified, 'arms': {'03': {'sha256': 'different'}}}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            receipt = root / 'decision-4000.json'
            receipt.write_text(json.dumps(copied), encoding='utf-8')
            with patch.object(decision_module, 'decide', return_value=verified):
                with self.assertRaisesRegex(ValueError, 'does not match'):
                    decision_module.accepted(root, 'extend', {}, receipt)

    def test_time_scale_statistic_rejects_missing_clip_or_changed_mean(self):
        cases = [{'id': '0001-a', 'source': 'one'}, {'id': '0002-b', 'source': 'two'}]
        values = {h: dict.fromkeys(decision_module.LAG_STATS, 1.) for h in decision_module.LAGS}
        rows = [{'case': c['id'][:4], 'source': c['source'], 'frames': 6, 'common_start_pairs': 2,
                 'lags': values} for c in cases]
        lag = {'by_source': dict.fromkeys(('one', 'two'), values), 'source_macro': values, 'clips': rows}
        with self.assertRaisesRegex(ValueError, 'clip coverage'):
            decision_module.lag_coverage(cases, {**lag, 'clips': rows[:1]})
        changed = {**values, '1': {**values['1'], 'relative_mae': .5}}
        with self.assertRaisesRegex(ValueError, 'Wrong time-scale macro'):
            decision_module.lag_coverage(cases, {**lag, 'source_macro': changed})
