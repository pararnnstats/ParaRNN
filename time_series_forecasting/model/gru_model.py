import torch
import torch.nn as nn
from torch.nn import Parameter
import torch.jit as jit
from torch import Tensor
from typing import List, Tuple, Optional
import warnings
import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from utils.embed import DataEmbedding

class PytorchGRU(nn.Module):
    def __init__(self, input_size, embed_size, hidden_size, output_size, num_layers=1, nonlinearity='tanh',
                 pos_enc=True, temp_enc=True, embed='timeF', freq='h', dropout_embed=0.1,
                 dropout_rnn=0.1):
        super(PytorchGRU, self).__init__()

        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.embedding = DataEmbedding(input_size, embed_size, pos_enc, temp_enc, embed, freq, dropout_embed)
        self.gru = nn.GRU(input_size=embed_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=False,
                            dropout=dropout_rnn)
        self.fc = nn.Linear(hidden_size, output_size)
    
    def _init_states(self, bsz):
        weight = next(self.parameters()).data
        hiddenState = weight.new_zeros((self.num_layers, bsz, self.hidden_size))
        return hiddenState
    
    def forward(self, input, input_mark, states=None):
        # input.size = bsz x seq_len x input_size
        x = self.embedding(input, input_mark)
        x = x.permute(1, 0, 2).contiguous()
        # x.shape = seq_len x bsz x input_size
        
        if states is None or len(states) == 0:
            states = self._init_states(x.shape[1])
        
        gru_out, hidden_state = self.gru(x, states)
        out = self.fc(gru_out)    

        return out, hidden_state


class ParaGRU(nn.Module):
    def __init__(self, input_size, embed_size, hidden_size, output_size, num_layers=1, update_nonlinearity='tanh',
                 pos_enc=True, temp_enc=True, embed='timeF', freq='h',
                 dropout_embed=0.1, dropout_rnn=0.0, dropout=0.0, 
                 d_s=2, K=None, mlp_size=None, rnn_layernorm=False, device=torch.device('cuda:3'),
                 ffn_flag=True, init_flag=False):
        super(ParaGRU, self).__init__()

        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.init_flag = init_flag
        self.d_s = d_s
        
        self.embedding = DataEmbedding(input_size, embed_size, pos_enc, temp_enc, embed, freq, dropout_embed)
        self.gru = nn.GRU(input_size=embed_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=False,
                            dropout=dropout_rnn)

        self.fc = nn.Linear(hidden_size, output_size)
        self._init_weights()
        
        # for standard FFN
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
        gru_output = x
        output = self.act(self.fc1(gru_output))
        output = self.dropout_ffn(self.fc2(output))
        output = self.layernorm(output + gru_output)
        
        return output
    
    def block_diag_mask(self, d_s, x, n):
        init = x.new_ones((x.shape[-1], x.shape[-1]))
        l = [init[i*d_s:(i+1)*d_s,(i)*d_s:(i+1)*d_s] for i in range(int(init.shape[0]/d_s))]
        y = torch.block_diag(*l)
        out = torch.cat([y for _ in range(n)])
        return out.to(device=x.device, dtype=x.dtype)
            
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight_hh' in name:
                param.data.mul_(self.block_diag_mask(self.d_s, param.data, 3))
                param.register_hook(lambda grad: grad.mul_(self.block_diag_mask(self.d_s, grad, 3)))
    
    def _init_states(self, bsz):
        weight = next(self.parameters()).data
        hiddenState = weight.new_zeros((self.num_layers, bsz, self.hidden_size))
        return hiddenState
    
    def forward(self, input, input_mark, states=None):
        # input.size = bsz x seq_len x input_size
        x = self.embedding(input, input_mark)
        x = x.permute(1, 0, 2).contiguous()
        # x.shape = seq_len x bsz x input_size
    
        if states is None or len(states) == 0:
            states = self._init_states(x.shape[1])
        
        gru_out, hiddenState = self.gru(x, states)
        if self.ffn_flag:
            gru_out = self.ffn_forward(gru_out)
        out = self.fc(gru_out)    

        return out, hiddenState