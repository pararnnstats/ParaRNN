"""Paired data streams and private held-out evaluation used by the later studies."""
import hashlib
import numpy as np
import torch
from .adding_data import get_batch


class DataStreams:
    """Advance separate train/test streams without consuming model randomness."""
    def __init__(self, seed):
        self.states = {}
        self.fingerprints = {}
        for flag, offset in [('train', 1000000), ('test', 2000000)]:
            self.states[flag] = (torch.Generator().manual_seed(offset + seed).get_state(),
                                 np.random.RandomState(offset + seed).get_state())

    def get_batch(self, args, flag='train'):
        previous = torch.get_rng_state(), np.random.get_state()
        torch.set_rng_state(self.states[flag][0])
        np.random.set_state(self.states[flag][1])
        try:
            output = get_batch(args, flag)
            self.states[flag] = torch.get_rng_state(), np.random.get_state()
            if flag not in self.fingerprints:
                self.fingerprints[flag] = hashlib.sha256(
                    b''.join(x.numpy().tobytes() for x in output)).hexdigest()
            return output
        finally:
            torch.set_rng_state(previous[0])
            np.random.set_state(previous[1])


def heldout_mse(model, length, count, seed):
    """Evaluate fresh deterministic examples in batches of 100 using private RNGs."""
    tg = torch.Generator().manual_seed(seed)
    ng = np.random.RandomState(seed)
    was_training = model.training
    model.eval()
    total = 0.0
    try:
        with torch.no_grad():
            for start in range(0, count, 100):
                size = min(100, count - start)
                values = torch.rand(length, size, generator=tg)
                markers = torch.zeros_like(values)
                for i in range(size):
                    markers[ng.randint(length // 2), i] = 1
                    markers[ng.randint(length // 2, length), i] = 1
                data = torch.stack((values, markers), dim=-1)
                target = (values * markers).sum(dim=0)
                device = next(model.parameters()).device
                mse = torch.nn.functional.mse_loss(model(data.to(device)).squeeze(1), target.to(device))
                if not torch.isfinite(mse).item():
                    raise FloatingPointError('Nonfinite held-out MSE')
                total += float(mse.item()) * size
        return total / count
    finally:
        model.train(was_training)
