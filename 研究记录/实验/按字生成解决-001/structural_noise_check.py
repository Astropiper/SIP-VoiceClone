"""Throwaway structural noise-cancellation diagnostic, no parameter training."""
import importlib.util
from pathlib import Path
import sys
import torch

spec = importlib.util.spec_from_file_location('checked_model', Path(__file__).with_name('condition_model.py'))
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
torch.set_num_threads(1)
torch.manual_seed(3)
net = module.Model(module.Config(20, width=8, blocks=2, acoustic_dim=32), torch.zeros(32), torch.ones(32))
with torch.no_grad():
    net.output.weight.normal_()
    net.output.bias.normal_()
ids = torch.tensor([[2, 3, 4]])
h, _, _ = net.encode(ids, torch.tensor([3]))
condition, n, valid = net.expand(h, torch.tensor([[3, 3, 3]]))
_, _, vectors = torch.linalg.svd(net.input.weight.detach(), full_matrices=True)
perturbation = vectors[-1]
state = torch.randn(1, 9, 32)
with torch.inference_mode():
    first = net.field(state, torch.tensor([.4]), condition, valid)
    second = net.field(state + perturbation, torch.tensor([.4]), condition, valid)
print('nullspace velocity delta', float((first - second).abs().max()))
print('perturbation norm', float(perturbation.norm()))
print('rank', int(torch.linalg.matrix_rank(net.input.weight)), 'input dimension', len(perturbation))
