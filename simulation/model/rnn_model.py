import math
import torch
import torch.nn as nn

class vanilla_RNN(nn.Module):

    def __init__(self, input_size, hidden_size, num_layers=1, nonlinearity='tanh', nclasses=10, seed=123, rho=1.0):
        super(vanilla_RNN, self).__init__()
        self.nonlinearity = nonlinearity
        nonlinearity = 'tanh'
        self.rnn = nn.RNN(input_size, hidden_size, num_layers=num_layers, nonlinearity=nonlinearity)
        self.fc = nn.Linear(hidden_size, nclasses)
        self.hidden_size = hidden_size
        self.rho = rho
        self._init_weight(seed)
        self._count_params()
        self.sigmoid = nn.Sigmoid()

    def _init_weight(self, seed):
        """
        rnn.weight_ih_l0, rnn.weight_hh_l0,
        rnn.bias_hh_l0, rnn.bias_ih_l0
        fc.weight, fc.bias
        """
        i = 1
        for (name, param) in self.named_parameters():
            torch.manual_seed(seed + i)
            i += 1
            if 'weight_hh' in name:
                nn.init.normal_(param, mean=0, std=1)
                with torch.no_grad():
                    param.mul_(self.rho / torch.linalg.eigvals(param).abs().max())
            elif 'weight_ih' in name:
                nn.init.normal_(param, mean=0, std=1)
            elif 'bias' in name:
                nn.init.uniform_(param)
            else:
                nn.init.normal_(param)

    def _init_hidden(self, input):
        return torch.zeros(size=(1, input.shape[1], self.hidden_size), device=input.device, dtype=input.dtype)

    def _count_params(self):
        params = list(self.parameters())
        total_params = sum((torch.numel(x) for x in params if x.size()))
        print('total params: ', total_params)

    def forward(self, input, state=None):
        if state is None or len(state) == 0:
            state = self._init_hidden(input)
        (rnn_out, _) = self.rnn(input, state)
        if self.nonlinearity == 'linear':
            rnn_out = torch.atanh(rnn_out)
            print('apply atanh')
        out = self.fc(rnn_out[-1])
        return out

class ParaRNN_torch(nn.Module):

    def __init__(self, input_size, hidden_size, d_s, num_layers=1, nonlinearity='tanh', nclasses=10, seed=123, init_flag=False, rnn_layernorm=False, device=torch.device('cpu')):
        super(ParaRNN_torch, self).__init__()
        self.nonlinearity = nonlinearity
        self.d_s = d_s
        self.K = int(hidden_size // d_s)
        self.init_flag = init_flag
        self.device = device
        self.rnn_layernorm = rnn_layernorm
        self.layernorm_layer = nn.LayerNorm(hidden_size)
        self.rnn = nn.RNN(input_size, hidden_size, num_layers=num_layers, nonlinearity=nonlinearity)
        self.fc = nn.Linear(hidden_size, nclasses)
        self.hidden_size = hidden_size
        self._init_weights(seed)
        self._count_params()

    def _init_weights(self, seed):
        for (name, param) in self.named_parameters():
            if 'weight_hh' in name:
                if self.init_flag and self.d_s == 2:
                    gamma_list = torch.randn(self.K, dtype=torch.float, device=self.device)
                    theta_list = torch.randn(self.K, dtype=torch.float, device=self.device) * math.pi * 2
                    self.blocks = [torch.tensor([[gamma_list[i] * math.cos(theta_list[i]), gamma_list[i] * math.sin(theta_list[i])], [gamma_list[i] * math.sin(theta_list[i]) * -1.0, gamma_list[i] * math.cos(theta_list[i])]]).contiguous() for i in range(self.K)]
                    param.data = torch.block_diag(*self.blocks)
                    assert param.requires_grad == True
                param.data.mul_(self.block_diag_mask(self.d_s, param.data, 1))
                param.register_hook(lambda grad: grad.mul_(self.block_diag_mask(self.d_s, grad, 1)))

    def block_diag_mask(self, d_s, x, n):
        init = x.new_ones((x.shape[-1], x.shape[-1]))
        l = [init[i * d_s:(i + 1) * d_s, i * d_s:(i + 1) * d_s] for i in range(int(init.shape[0] / d_s))]
        y = torch.block_diag(*l)
        out = torch.cat([y for _ in range(n)])
        return out.to(device=x.device, dtype=x.dtype)

    def _init_hidden(self, input):
        return torch.zeros(size=(1, input.shape[1], self.hidden_size), device=input.device, dtype=input.dtype)

    def _count_params(self):
        params = list(self.parameters())
        total_params = sum((torch.numel(x) for x in params if x.size() and x.requires_grad))
        print('total params: ', total_params)

    def forward(self, input, state=None):
        if state is None or len(state) == 0:
            state = self._init_hidden(input)
        (rnn_out, _) = self.rnn(input, state)
        if self.nonlinearity == 'linear':
            rnn_out = torch.atanh(rnn_out)
            print('apply atanh')
        if self.rnn_layernorm:
            rnn_out = self.layernorm_layer(rnn_out)
        out = self.fc(rnn_out[-1])
        return out

class SingleSeriesParaRNN(ParaRNN_torch):
    """Keep replicate initialization, mask, optional LayerNorm, and FC head.

    Only the forward interface changes: return all time-step predictions and
    the recurrent state, so chronological chunks continue the same sequence.
    """

    def forward(self, input, state=None):
        if state is None or len(state) == 0:
            state = self._init_hidden(input)
        (output, state) = self.rnn(input, state)
        if self.rnn_layernorm:
            output = self.layernorm_layer(output)
        return (self.fc(output), state)
