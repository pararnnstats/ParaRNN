import torch
import torch.nn as nn
import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from utils.embed import DataEmbedding

class vanilla_RNN(nn.Module):
    def __init__(self, input_size, embed_size, hidden_size, output_size, num_layers=1, nonlinearity='tanh',
                 pos_enc=True, temp_enc=True, embed='timeF', freq='h', dropout_embed=0.1,
                 dropout_rnn=0.1):
        super(vanilla_RNN, self).__init__()
        self.num_layers = num_layers
        self.embedding = DataEmbedding(input_size, embed_size, pos_enc, temp_enc, embed, freq, dropout_embed)
        self.rnn = nn.RNN(embed_size, hidden_size, num_layers=num_layers, nonlinearity=nonlinearity,
                          dropout=dropout_rnn)
        self.fc = nn.Linear(hidden_size, output_size, bias=True)
        self.hidden_size = hidden_size 
    
    def _init_hidden(self, input):
        return torch.zeros(size=(self.num_layers, input.shape[1], self.hidden_size),
                           device=input.device, dtype=input.dtype)
    
    def forward(self, input, input_mark, state=None):
        # input.size = bsz x seq_len x input_size
        x = self.embedding(input, input_mark)
        x = x.permute(1, 0, 2).contiguous()
        # x.shape = seq_len x bsz x input_size
        
        if state is None or len(state)==0:
            state = self._init_hidden(x)

        # rnn_out.shape = seq_len x bsz x input_size
        rnn_out, hidden_state = self.rnn(x, state)
        out = self.fc(rnn_out)
        
        return out, hidden_state

class ParaRNN_torch(nn.Module):
    def __init__(self, input_size, embed_size, hidden_size, output_size, num_layers=1, update_nonlinearity='tanh',
                 pos_enc=True, temp_enc=True, embed='timeF', freq='h',
                 dropout_embed=0.1, dropout_rnn=0.0, dropout=0.0, 
                 d_s=2, K=None, mlp_size=None, rnn_layernorm=False, device=torch.device('cuda:3'),
                 ffn_flag=True, init_flag=False):
        
        super(ParaRNN_torch, self).__init__()
        
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.init_flag = init_flag
        self.d_s = d_s
        self.K = int(hidden_size // d_s) if K is None else K
        self.device = device
        
        self.embedding = DataEmbedding(input_size, embed_size, pos_enc, temp_enc, embed, freq, dropout_embed)
        self.rnn = nn.RNN(embed_size, hidden_size, num_layers=num_layers, nonlinearity=update_nonlinearity,
                          dropout=dropout_rnn)
        self.fc = nn.Linear(hidden_size, output_size, bias=True)
        self._init_weights()
        
        # for standard FFN
        self.ffn_flag = ffn_flag
        if mlp_size is None:
            self.mlp_size = int(self.hidden_size // 2)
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
    
    def forward(self, input, input_mark, state=None):
        # input.size = bsz x seq_len x input_size
        x = self.embedding(input, input_mark)
        x = x.permute(1, 0, 2).contiguous()
        # x.shape = seq_len x bsz x input_size
        
        if state is None or len(state)==0:
            state = self._init_hidden(x)

        # rnn_out.shape = seq_len x bsz x input_size
        rnn_out, hidden_state = self.rnn(x, state)
        if self.ffn_flag:
            rnn_out = self.ffn_forward(rnn_out)
        out = self.fc(rnn_out)
        
        return out, hidden_state