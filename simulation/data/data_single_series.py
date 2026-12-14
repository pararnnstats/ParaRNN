"""One continuous ARMA input and per-time targets from the replicate DGP.

The original generator owns all parameter initialization. Only its last-step
output selection changes: the same RNN and FC layer now emit a target each step.
"""
import fcntl
import hashlib
import os
from pathlib import Path
import torch
from data import data_replicate
from model import rnn_model
from data.data_replicate import generate_arma_input, vanilla_RNN
PROTOCOL = 'single_arma_rho1_v1'

def dgp_fingerprint():
    sources = [Path(__file__), Path(data_replicate.__file__), Path(rnn_model.__file__)]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}

def generate_single_series(n_targets, seed=123, burnin=500, chunk_length=128):
    if n_targets < 1 or burnin < 0 or chunk_length < 1:
        raise ValueError('Positive series/chunk lengths and nonnegative burnin required')
    inputs = generate_arma_input(n_targets + burnin, 1, 1, seed=seed)
    teacher = vanilla_RNN(1, 128, num_layers=1, nonlinearity='tanh', nclasses=10, seed=seed, rho=1.0)
    teacher.eval()
    means = torch.empty(n_targets + burnin, 10)
    state = None
    with torch.no_grad():
        for left in range(0, len(inputs), chunk_length):
            right = min(left + chunk_length, len(inputs))
            (output, state) = teacher.rnn(inputs[left:right], state)
            means[left:right] = teacher.fc(output)[:, 0]
    noise = torch.randn(means.shape, generator=torch.Generator().manual_seed(seed - 1))
    return {'inputs': inputs[burnin:, 0].contiguous(), 'targets': (means + noise)[burnin:].contiguous(), 'teacher_state': teacher.state_dict()}

def load_single_series(n_train, n_val=5000, n_test=5000, max_train=40000, seed=123, burnin=500, cache_dir=None):
    if not (0 < n_train <= max_train and n_val > 0 and (n_test > 0) and (burnin >= 0)):
        raise ValueError('Invalid chronological split or burnin')
    n_targets = max_train + n_val + n_test
    config = dict(protocol=PROTOCOL, n_targets=n_targets, seed=seed, burnin=burnin, rho=1.0, input_size=1, hidden_size=128, nclasses=10, dgp_source_sha256=dgp_fingerprint())

    def generate():
        payload = generate_single_series(n_targets, seed=seed, burnin=burnin)
        payload['config'] = config
        return payload
    if cache_dir is None:
        payload = generate()
    else:
        directory = Path(cache_dir)
        directory.mkdir(parents=True, exist_ok=True)
        filename = directory / f'single_seed{seed}_N{n_targets}_burnin{burnin}_rho1p0.pt'
        with filename.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if filename.is_file():
                payload = torch.load(filename, map_location='cpu', weights_only=True)
                if payload.get('config') != config:
                    raise ValueError(f'Cache protocol/source mismatch: {filename}')
            else:
                payload = generate()
                temporary = filename.with_name(filename.name + f'.{os.getpid()}.tmp')
                torch.save(payload, temporary)
                temporary.replace(filename)
    (inputs, targets) = (payload['inputs'], payload['targets'])
    if inputs.shape != (n_targets, 1) or targets.shape != (n_targets, 10):
        raise ValueError('Cached input/target dimensions do not match the protocol')
    if not torch.isfinite(inputs).all() or not torch.isfinite(targets).all():
        raise ValueError('Nonfinite values in generated series')
    torch.manual_seed(seed - 1)
    return (inputs, targets, max_train - n_train, max_train, max_train + n_val)
