import torch
import numpy as np

def get_batch(args, flag='train'):
    """Generate the adding problem dataset"""
    if flag == 'train':
        batch_size = args.batch_size
    elif flag == 'test':
        batch_size = args.batch_size_test
    add_values = torch.rand(args.time_steps, batch_size, requires_grad=False)
    add_indices = torch.zeros_like(add_values)
    half = int(args.time_steps / 2)
    for i in range(batch_size):
        first_half = np.random.randint(half)
        second_half = np.random.randint(half, args.time_steps)
        add_indices[first_half, i] = 1
        add_indices[second_half, i] = 1
    inputs = torch.stack((add_values, add_indices), dim=-1)
    targets = torch.mul(add_values, add_indices).sum(dim=0)
    return (inputs, targets)
