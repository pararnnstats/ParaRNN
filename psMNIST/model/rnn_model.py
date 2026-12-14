import torch
import torch.nn as nn

import math
import sys
from pathlib import Path

class PytorchRNN_psMNIST(nn.Module):
    def __init__(self, input_size, hidden_size, nclasses, num_layers, update_nonlinearity, device,
                 batch_first=False, bidirectional=False, is_shared_bidirectional=True,
                 bias=True, dropout_rnn=0.1):
        super(PytorchRNN_psMNIST, self).__init__()
        self.batch_first = batch_first
        self.rnn = nn.RNN(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, 
                          nonlinearity=update_nonlinearity, bias=bias, batch_first=batch_first,
                          bidirectional=bidirectional, dropout=dropout_rnn)
        # self.rnn = nn.Sequential([pararnn(...)] for i in range(num_layers))
        rnn_out_size = hidden_size*2 if bidirectional else hidden_size
        self.classifier = nn.Linear(rnn_out_size, nclasses)

    def forward(self, input, hiddenState=None):
        x, _ = self.rnn(input, hiddenState)
        out = x[:, -1, :] if self.batch_first else x[-1]
        out = self.classifier(out)
        return out       


class ParaRNN_torch(nn.Module):
    def __init__(self, input_size, hidden_size, nclasses, num_layers, update_nonlinearity,
                 d_s=2, K=None,
                 batch_first=False, dropout=0.1, dropout_rnn=0.1, mlp_size=None,
                 ffn_flag=True, init_flag=False, device=torch.device('cuda:3')):
        
        super(ParaRNN_torch, self).__init__()
        
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.init_flag = init_flag
        self.d_s = d_s
        self.K = int(hidden_size // d_s) if K is None else K
        self.device = device
                
        self.rnn = nn.RNN(input_size, hidden_size, num_layers=num_layers, nonlinearity=update_nonlinearity,
                          dropout=dropout_rnn)
        self.fc = nn.Linear(hidden_size, nclasses, bias=True)
        self._init_weights()
        
        # for standard FFN
        self.ffn_flag = ffn_flag
        if mlp_size is None:
            self.mlp_size = int(self.hidden_size // 2)
        else:
            self.mlp_size = mlp_size
        if ffn_flag:
            self._init_ffn(dropout)
    
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight_hh' in name:
                if self.init_flag:
                    gamma_list = torch.randn(self.K, dtype=torch.float, device=self.device)
                    theta_list = torch.randn(self.K, dtype=torch.float, device=self.device) * math.pi * 2
                    self.blocks = [torch.tensor([[gamma_list[i]*math.cos(theta_list[i]), gamma_list[i]*math.sin(theta_list[i])],
                                                [gamma_list[i]*math.sin(theta_list[i])*(-1.0), gamma_list[i]*math.cos(theta_list[i])]]).contiguous() 
                                for i in range(self.K)]
                    param.data = torch.block_diag(*self.blocks)
                    assert param.requires_grad == True
            
                param.data.mul_(self.block_diag_mask(self.d_s, param.data, 1))
                param.register_hook(lambda grad: grad.mul_(self.block_diag_mask(self.d_s, grad, 1))) 
    
    def block_diag_mask(self, d_s, x, n):
        init = x.new_ones((x.shape[-1], x.shape[-1]))
        l = [init[i*d_s:(i+1)*d_s,(i)*d_s:(i+1)*d_s] for i in range(int(init.shape[0]/d_s))]
        y = torch.block_diag(*l)
        out = torch.cat([y for _ in range(n)])
        return out.to(device=x.device, dtype=x.dtype) 
    
    def _init_hidden(self, input):
        return torch.zeros(size=(self.num_layers, input.shape[1], self.hidden_size),
                           device=input.device, dtype=input.dtype)
        
    def _init_ffn(self, dropout):
        self.fc1 = nn.Linear(self.hidden_size, self.mlp_size)
        self.fc2 = nn.Linear(self.mlp_size, self.hidden_size)
        self.act = nn.ReLU()
        self.layernorm = nn.LayerNorm(self.hidden_size)
        self.dropout_ffn = nn.Dropout(dropout)
    
    def ffn_forward(self, x):
        gru_output = x
        output = self.act(self.fc1(gru_output))
        output = self.dropout_ffn(self.fc2(output))
        output = self.layernorm(output + gru_output)
        
        return output
    
    def forward(self, input, state=None):
        # input.size = seq_len x bsz x input_size
        
        if state is None or len(state)==0:
            state = self._init_hidden(input)

        # rnn_out.shape = seq_len x bsz x input_size
        rnn_out, hidden_state = self.rnn(input, state)
        if self.ffn_flag:
            rnn_out = self.ffn_forward(rnn_out)
        out = self.fc(rnn_out[-1])
        
        return out



class PytorchRNN_psMNIST_identity_init(nn.Module):
    def __init__(self, input_size, hidden_size, nclasses, num_layers, update_nonlinearity, device,
                 batch_first=False, bidirectional=False, is_shared_bidirectional=True,
                 bias=True, dropout_rnn=0.1):
        super(PytorchRNN_psMNIST_identity_init, self).__init__()
        self.batch_first = batch_first
        self.rnn = nn.RNN(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, 
                          nonlinearity=update_nonlinearity, bias=bias, batch_first=batch_first,
                          bidirectional=bidirectional, dropout=dropout_rnn)
        rnn_out_size = hidden_size*2 if bidirectional else hidden_size
        self.classifier = nn.Linear(rnn_out_size, nclasses)
        self._init_weights()
    
    def _init_weights(self):
        for name, param in self.rnn.named_parameters():
            if 'weight_hh' in name:
                param.data.copy_(torch.eye(128))

    def forward(self, input, hiddenState=None):
        x, _ = self.rnn(input, hiddenState)
        out = x[:, -1, :] if self.batch_first else x[-1]
        out = self.classifier(out)
        return out

class PytorchRNN_psMNIST_R4(nn.Module):
    def __init__(self, input_size, hidden_size, nclasses, num_layers, update_nonlinearity, device,
                 batch_first=False, bidirectional=False, is_shared_bidirectional=True,
                 bias=True, dropout_rnn=0.1):
        super(PytorchRNN_psMNIST_R4, self).__init__()
        self.batch_first = batch_first
        self.rnn = nn.RNN(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, 
                          nonlinearity=update_nonlinearity, bias=bias, batch_first=batch_first,
                          bidirectional=bidirectional, dropout=dropout_rnn)
        rnn_out_size = hidden_size*2 if bidirectional else hidden_size
        self.classifier = nn.Linear(rnn_out_size, nclasses)
        self._init_weights()
    
    def _init_weights(self):
        for name, param in self.rnn.named_parameters():
            if 'weight_hh' in name:
                with torch.no_grad():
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

                    weight_hh = torch.zeros(128, 128)
                    for i, block in enumerate(blocks):
                        start = i * 4
                        weight_hh[i*4:i*4+4, i*4:i*4+4] = block

                    param.copy_(weight_hh)
    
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

    def forward(self, input, hiddenState=None):
        x, _ = self.rnn(input, hiddenState)
        out = x[:, -1, :] if self.batch_first else x[-1]
        out = self.classifier(out)
        return out
        
        
        
        
         