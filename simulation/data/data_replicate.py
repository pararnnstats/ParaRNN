from model.rnn_model import vanilla_RNN
import torch
from torch.utils.data import Dataset
import math
import numpy as np
from statsmodels.tsa.arima_process import arma_generate_sample

def generate_input(total_len, input_size, nsamples, seed=123):
    gen = torch.Generator()
    gen = gen.manual_seed(seed)
    x = torch.randn((total_len, nsamples, input_size), generator=gen) * 2 + 5
    return x

def generate_arma_input(total_len, input_size, nsamples, seed=123, ar_coef=0.7, ma_coef=0.3):
    np.random.seed(seed)
    random_int_array = np.random.randint(2 ** 32 - 1, size=nsamples)
    ar_params = [1.0, -ar_coef]
    ma_params = [1.0, ma_coef]
    data_list = []
    for i in range(nsamples):
        np.random.seed(random_int_array[i])
        arima_data = arma_generate_sample(ar_params, ma_params, total_len)
        data_list.append(arima_data)
    ts = ts = torch.tensor(np.asarray(data_list), dtype=torch.float).permute(1, 0).unsqueeze(-1)
    return ts

def data_generation(total_len, input_size, nsamples, hidden_size, num_layers=1, nonlinearity='tanh', nclasses=10, device=torch.device('cuda:0'), seed=123, arima=False, rho=1.0, noise_var=1.0):
    if not math.isfinite(noise_var) or noise_var <= 0:
        raise ValueError('noise_var must be finite and positive')
    if arima:
        input = generate_arma_input(total_len, input_size, nsamples, seed)
    else:
        input = generate_input(total_len, input_size, nsamples, seed)
    input = input.to(device)
    model = vanilla_RNN(input_size, hidden_size, num_layers, nonlinearity, nclasses, seed=seed, rho=rho)
    model = model.to(device)
    model.eval()
    y = model(input)
    y = y.detach()
    torch.manual_seed(seed - 1)
    noise = torch.empty_like(y).normal_(mean=0, std=1)
    if noise_var != 1.0:
        noise.mul_(math.sqrt(noise_var))
    y = noise + y
    print('label values', torch.unique(y))
    return (input, y)

class load_dataset(Dataset):

    def __init__(self, total_len, input_size, nsamples, hidden_size, nclasses, device=torch.device('cuda:0'), nonlinearity='tanh', seed=123, arima=False, rho=1.0, noise_var=1.0):
        (self.x, self.y) = data_generation(total_len, input_size, nsamples, hidden_size, nclasses=nclasses, device=device, nonlinearity=nonlinearity, seed=seed, arima=arima, rho=rho, noise_var=noise_var)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        x = self.x[:, index, :]
        y = self.y[index]
        return (x, y)
