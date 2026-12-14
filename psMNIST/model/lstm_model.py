import torch
import torch.nn as nn
import math

class PytorchLSTM_psMNIST(nn.Module):
    def __init__(self, input_size, hidden_size, nclasses, num_layers, update_nonlinearity, device,
                 batch_first=False, bidirectional=False, is_shared_bidirectional=True,
                 bias=True, proj_size=0, dropout=0.0, dropout_rnn=0.0):
        super(PytorchLSTM_psMNIST, self).__init__()

        self.batch_first = batch_first
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
                            bias=bias, batch_first=batch_first, bidirectional=bidirectional, dropout=dropout_rnn)
        lstm_out_size = hidden_size*2 if bidirectional else hidden_size
        self.classifier = nn.Linear(lstm_out_size, nclasses)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, input, hiddenState=None, cellState=None):
        x, _ = self.lstm(input)
        x = self.dropout(x)
        out = x[:, -1, :] if self.batch_first else x[-1]
        out = self.classifier(out)
        return out  


class ParaLSTM_torch(nn.Module):
    def __init__(self, input_size, hidden_size, nclasses, num_layers, device,
                 bidirectional=False, d_s=2, K=None, batch_first=False,
                 dropout=0.1, dropout_lstm=0.1, mlp_size=None,
                 rnn_layernorm=False, ffn_flag=True, init_flag=False):
        super(ParaLSTM_torch, self).__init__()

        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.init_flag = init_flag
        self.d_s = d_s
        self.dropout = nn.Dropout(dropout)
        
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=False,
                            dropout=dropout_lstm)
        self.fc = nn.Linear(hidden_size, nclasses)
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
        
        # for standard FFN
        self.ffn_flag = ffn_flag
        self.mlp_size = int(self.hidden_size // 2) if mlp_size is None else mlp_size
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
        l = [init[i*d_s:(i+1)*d_s,(i)*d_s:(i+1)*d_s] for i in range(int(init.shape[0]/d_s))]
        y = torch.block_diag(*l)
        out = torch.cat([y for _ in range(n)])
        return out.to(device=x.device, dtype=x.dtype)
    
    def init_complex(self, param, num):
        K = int(self.hidden_size // self.d_s)
        gamma_list = torch.randn(K, dtype=param.dtype, device=param.device)
        theta_list = torch.randn(K, dtype=param.dtype, device=param.device) * math.pi * 2
        blocks = [torch.tensor([[gamma_list[i]*math.cos(theta_list[i]), gamma_list[i]*math.sin(theta_list[i])],
                                    [gamma_list[i]*math.sin(theta_list[i])*(-1.0), gamma_list[i]*math.cos(theta_list[i])]]).contiguous() 
                    for i in range(K)]
        out = torch.block_diag(*blocks)
        if num > 1:
            for i in range(num - 1):
                out = torch.cat((out, self.init_complex(param, 1)), dim=0)
        return out
            
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight_hh' in name:
                if self.init_flag:
                    param.data = self.init_complex(param, 4)
                param.data.mul_(self.block_diag_mask(self.d_s, param.data, 4))
                param.register_hook(lambda grad: grad.mul_(self.block_diag_mask(self.d_s, grad, 4)))
    
    def _init_states(self, bsz):
        weight = next(self.parameters()).data
        hiddenState = weight.new_zeros((self.num_layers, bsz, self.hidden_size))
        cellState = weight.new_zeros((self.num_layers, bsz, self.hidden_size))
        return hiddenState, cellState
    
    def forward(self, input, hiddenState=None, cellState=None):
        if hiddenState is None or len(hiddenState) == 0:
            hiddenState, cellState = self._init_states(input.shape[1])
        
        lstm_out, (hiddenState, cellState) = self.lstm(input, (hiddenState, cellState))
        lstm_out = self.dropout(lstm_out)
        
        if self.ffn_flag:
            lstm_out = self.ffn_forward(lstm_out)
        
        lstm_out = self.dropout(lstm_out)
        out = self.fc(lstm_out[-1])    

        return out


class PytorchLSTM_psMNIST_identity_init(nn.Module):
    def __init__(self, input_size, hidden_size, nclasses, num_layers, update_nonlinearity, device,
                 batch_first=False, bidirectional=False, is_shared_bidirectional=True,
                 bias=True, proj_size=0, dropout=0.0, dropout_rnn=0.0):
        super(PytorchLSTM_psMNIST_identity_init, self).__init__()

        self.batch_first = batch_first
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
                            bias=bias, batch_first=batch_first, bidirectional=bidirectional, dropout=dropout_rnn)
        lstm_out_size = hidden_size*2 if bidirectional else hidden_size
        self.classifier = nn.Linear(lstm_out_size, nclasses)
        self.dropout = nn.Dropout(dropout)
        self._init_weights()
    
    def _init_weights(self):
        for name, param in self.lstm.named_parameters():
            if 'weight_hh' in name:
                hidden_size = param.size(1)
                with torch.no_grad():
                    param.zero_()
                    nn.init.eye_(param[:hidden_size, :])
                    nn.init.eye_(param[hidden_size:2*hidden_size, :])
                    nn.init.eye_(param[2*hidden_size:3*hidden_size, :])
                    nn.init.eye_(param[3*hidden_size:, :])
    
    def forward(self, input, hiddenState=None, cellState=None):
        x, _ = self.lstm(input)
        x = self.dropout(x)
        out = x[:, -1, :] if self.batch_first else x[-1]
        out = self.classifier(out)
        return out 

        
    
class PytorchLSTM_psMNIST_R4(nn.Module):
    def __init__(self, input_size, hidden_size, nclasses, num_layers, update_nonlinearity, device,
                 batch_first=False, bidirectional=False, is_shared_bidirectional=True,
                 bias=True, proj_size=0, dropout=0.0, dropout_rnn=0.0):
        super(PytorchLSTM_psMNIST_R4, self).__init__()

        self.batch_first = batch_first
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
                            bias=bias, batch_first=batch_first, bidirectional=bidirectional, dropout=dropout_rnn)
        lstm_out_size = hidden_size*2 if bidirectional else hidden_size
        self.classifier = nn.Linear(lstm_out_size, nclasses)
        self.dropout = nn.Dropout(dropout)
        self._init_weights()
    
    def _init_weights(self):
        for name, param in self.lstm.named_parameters():
            if 'weight_hh' in name:
                with torch.no_grad():
                    ngates = param.shape[0] // 128
                    full_weight = torch.zeros_like(param)

                    for gate in range(ngates):
                        blocks = []
                        used_real_eigenvalues = set()

                        while len(blocks) < 16:
                            eig = torch.empty(1).uniform_(-1.0, 1.0).item()
                            if eig not in used_real_eigenvalues:
                                used_real_eigenvalues.add(eig)
                                blocks.append(self.real_jordan_block(eig))

                        for _ in range(16):
                            a = torch.empty(1).uniform_(-1.0, 1.0).item()
                            b = torch.empty(1).uniform_(0.1, 1.0).item()
                            blocks.append(self.complex_jordan_block(a, b))

                        weight = torch.zeros(128, 128)
                        for i, block in enumerate(blocks):
                            weight[i*4:i*4+4, i*4:i*4+4] = block
                        full_weight[gate * 128:(gate + 1) * 128, :] = weight
                        
                    param.copy_(full_weight)
    
    @staticmethod
    def real_jordan_block(eigenvalue):
        block = torch.eye(4) * eigenvalue
        block[0, 1] = 1.0
        block[1, 2] = 1.0
        block[2, 3] = 1.0
        return block
    
    @staticmethod
    def complex_jordan_block(real_part, imag_part):
        block = torch.zeros(4, 4)
        block[0:2, 0:2] = torch.tensor([
            [real_part, -imag_part],
            [imag_part,  real_part]
        ])
        block[2:4, 2:4] = torch.tensor([
            [real_part, -imag_part],
            [imag_part,  real_part]
        ])
        block[0:2, 2:4] = torch.eye(2)
        return block
    
    def forward(self, input, hiddenState=None, cellState=None):
        x, _ = self.lstm(input)
        x = self.dropout(x)
        out = x[:, -1, :] if self.batch_first else x[-1]
        out = self.classifier(out)
        return out  


