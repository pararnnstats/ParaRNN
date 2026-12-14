import torch
import torch.nn as nn

class PytorchLSTM(nn.Module):

    def __init__(self, input_size, hidden_size, output_size, num_layers=1, nonlinearity='tanh', dropout_rnn=0.1, dropout=0.0):
        super(PytorchLSTM, self).__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=False, dropout=dropout_rnn)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def _init_states(self, bsz):
        weight = next(self.parameters()).data
        hiddenState = weight.new_zeros((self.num_layers, bsz, self.hidden_size))
        cellState = weight.new_zeros((self.num_layers, bsz, self.hidden_size))
        return (hiddenState, cellState)

    def forward(self, input, states=None):
        x = input
        if states is None or len(states) == 0:
            (hiddenState, cellState) = self._init_states(x.shape[1])
        else:
            (hiddenState, cellState) = states
        (lstm_out, (hiddenState, cellState)) = self.lstm(x, (hiddenState, cellState))
        lstm_out = self.dropout(lstm_out)
        out = self.fc(lstm_out[-1])
        return out

class ParaLSTM(nn.Module):
    """ParaLSTM with blockwise normal initialization."""

    def __init__(self, input_size, hidden_size, output_size, num_layers=1, nonlinearity='tanh', dropout_rnn=0.0, dropout=0.0, d_s=2, K=None, mlp_size=None, rnn_layernorm=False, device=torch.device('cuda:3'), ffn_flag=True, init_flag=False):
        super(ParaLSTM, self).__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.init_flag = init_flag
        self.d_s = d_s
        self.K = hidden_size // d_s
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=False, dropout=dropout_rnn)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)
        self._init_weights()
        self.ffn_flag = ffn_flag
        if mlp_size is None:
            self.mlp_size = int(self.hidden_size // 2)
        if ffn_flag:
            self._init_ffn(dropout)

    def _init_ffn(self, dropout):
        self.fc1 = nn.Linear(self.hidden_size, self.mlp_size)
        self.fc2 = nn.Linear(self.mlp_size, self.hidden_size)
        self.act = nn.ReLU()
        self.layernorm = nn.LayerNorm(self.hidden_size)
        self.dropout_ffn = nn.Dropout(dropout)

    def ffn_forward(self, x):
        lstm_output = x
        output = self.act(self.fc1(lstm_output))
        output = self.dropout_ffn(self.fc2(output))
        output = self.layernorm(output + lstm_output)
        return output

    def block_diag_mask(self, d_s, x, n):
        init = x.new_ones((x.shape[-1], x.shape[-1]))
        l = [init[i * d_s:(i + 1) * d_s, i * d_s:(i + 1) * d_s] for i in range(int(init.shape[0] / d_s))]
        y = torch.block_diag(*l)
        out = torch.cat([y for _ in range(n)])
        return out.to(device=x.device, dtype=x.dtype)

    def _init_weights(self):
        for (name, param) in self.lstm.named_parameters():
            if 'weight_hh' in name:
                block = torch.zeros_like(param.data)
                for gate in range(4):
                    for k in range(self.K):
                        start = gate * self.hidden_size + k * self.d_s
                        end = start + self.d_s
                        block[start:end, k * self.d_s:(k + 1) * self.d_s] = torch.randn(self.d_s, self.d_s)
                param.data.copy_(block)
                param.register_hook(lambda grad: grad.mul_(self.block_diag_mask(self.d_s, grad, 4)))
            elif 'weight_ih' in name or 'bias' in name:
                nn.init.normal_(param.data, mean=0.0, std=1.0)

    def _init_states(self, bsz):
        weight = next(self.parameters()).data
        hiddenState = weight.new_zeros((self.num_layers, bsz, self.hidden_size))
        cellState = weight.new_zeros((self.num_layers, bsz, self.hidden_size))
        return (hiddenState, cellState)

    def forward(self, input, states=None):
        x = input
        if states is None or len(states) == 0:
            (hiddenState, cellState) = self._init_states(x.shape[1])
        else:
            (hiddenState, cellState) = states
        (lstm_out, (hiddenState, cellState)) = self.lstm(x, (hiddenState, cellState))
        if self.ffn_flag:
            lstm_out = self.ffn_forward(lstm_out)
        lstm_out = self.dropout(lstm_out)
        out = self.fc(lstm_out[-1])
        return out
