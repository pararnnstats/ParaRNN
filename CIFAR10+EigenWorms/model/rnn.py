import torch
import torch.nn as nn
import math

class PytorchRNN(nn.Module):
    def __init__(self, input_size, hidden_size, nclasses, num_layers, update_nonlinearity, device,
                 batch_first=False, bidirectional=False, is_shared_bidirectional=True,
                 bias=True, dropout_rnn=0.1):
        super(PytorchRNN, self).__init__()
        self.batch_first = batch_first
        self.rnn = nn.RNN(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, 
                          nonlinearity=update_nonlinearity, bias=bias, batch_first=batch_first,
                          bidirectional=bidirectional, dropout=dropout_rnn)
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
        
        self.batch_first = batch_first
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.init_flag = init_flag
        self.d_s = d_s
        self.K = int(hidden_size // d_s) if K is None else K
        self.device = device
                
        self.rnn = nn.RNN(input_size, hidden_size, num_layers=num_layers, nonlinearity=update_nonlinearity,
                          dropout=dropout_rnn, batch_first=batch_first)
        self.fc = nn.Linear(hidden_size, nclasses, bias=True)
        self._init_weights()
        
        # for standard FFN
        self.ffn_flag = ffn_flag
        self.mlp_size = int(self.hidden_size // 2) if mlp_size is None else mlp_size
        if ffn_flag:
            self._init_ffn(dropout)

        self.layernorm_after_rnn = nn.LayerNorm(self.hidden_size)
   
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
                else:
                    param.data.mul_(self.block_diag_mask(self.d_s, param.data, 1))
                param.register_hook(lambda grad: grad.mul_(self.block_diag_mask(self.d_s, grad, 1))) 
    
    def block_diag_mask(self, d_s, x, n):
        init = x.new_ones((x.shape[-1], x.shape[-1]))
        l = [init[i*d_s:(i+1)*d_s,(i)*d_s:(i+1)*d_s] for i in range(int(init.shape[0]/d_s))]
        y = torch.block_diag(*l)
        out = torch.cat([y for _ in range(n)])
        return out.to(device=x.device, dtype=x.dtype) 
    
    def _init_hidden(self, input):
        bsz = input.shape[0] if self.batch_first else input.shape[1]
        return torch.zeros(size=(self.num_layers, bsz, self.hidden_size),
                           device=input.device, dtype=input.dtype)
        
    def _init_ffn(self, dropout):
        self.fc1 = nn.Linear(self.hidden_size, self.mlp_size)
        self.fc2 = nn.Linear(self.mlp_size, self.hidden_size)
        self.fc3 = nn.Linear(self.hidden_size, self.hidden_size)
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
        # newly added layer normalization
        rnn_out = self.layernorm_after_rnn(rnn_out)
        if self.ffn_flag:
            rnn_out = self.ffn_forward(rnn_out)
        rnn_out = rnn_out[:, -1, :] if self.batch_first else rnn_out[-1]
        out = self.fc(rnn_out)
        
        return out