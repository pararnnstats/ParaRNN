import torch
import torch.nn as nn
import math

class PytorchLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, nclasses, num_layers, update_nonlinearity, device,
                 batch_first=False, bidirectional=False, is_shared_bidirectional=True,
                 bias=True, proj_size=0, dropout=0.0, dropout_rnn=0.0):
        super(PytorchLSTM, self).__init__()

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

        self.batch_first = batch_first
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.init_flag = init_flag
        self.d_s = d_s
        self.dropout = nn.Dropout(dropout)
        
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=batch_first,
                            dropout=dropout_lstm)
        self.fc = nn.Linear(hidden_size, nclasses)
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
        
        # for standard FFN
        self.ffn_flag = ffn_flag
        self.mlp_size = int(self.hidden_size // 2) if mlp_size is None else mlp_size
        if ffn_flag:
            self._init_ffn(dropout)
            
        # layer normalization
        self.layernorm_after_lstm = nn.LayerNorm(self.hidden_size)
        
    def _init_ffn(self, dropout):
        self.fc1 = nn.Linear(self.hidden_size, self.mlp_size)
        self.fc2 = nn.Linear(self.mlp_size, self.hidden_size)
        self.fc3 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act = nn.ReLU()
        self.layernorm = nn.LayerNorm(self.hidden_size)
        self.dropout_ffn = nn.Dropout(dropout)
        
    
    def ffn_forward(self, x):
        lstm_output = x
        output = self.act(self.fc1(lstm_output))
        output = self.dropout_ffn(self.fc2(output))
        # output = self.act(self.fc3(lstm_output))
        # output = self.dropout_ffn(output)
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
        # hiddenState = torch.randn((self.num_layers, bsz, self.hidden_size), device=weight.device, dtype=weight.dtype)
        # cellState = torch.randn((self.num_layers, bsz, self.hidden_size), device=weight.device, dtype=weight.dtype)
        return hiddenState, cellState
    
    def forward(self, input, hiddenState=None, cellState=None):
        if hiddenState is None or len(hiddenState) == 0:
            hiddenState, cellState = self._init_states(input.shape[0] if self.batch_first else input.shape[1])
        
        lstm_out, (hiddenState, cellState) = self.lstm(input, (hiddenState, cellState))
        lstm_out = self.dropout(lstm_out)
        lstm_out = self.layernorm_after_lstm(lstm_out)
        
        if self.ffn_flag:
            lstm_out = self.ffn_forward(lstm_out)
        
        lstm_out = self.dropout(lstm_out)
        lstm_out = lstm_out[:, -1, :] if self.batch_first else lstm_out[-1]
        out = self.fc(lstm_out)    

        return out

class chrono_LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, nclasses, num_layers, update_nonlinearity, device,
                 batch_first=False, bidirectional=False, is_shared_bidirectional=True,
                 bias=True, proj_size=0, dropout=0.0, dropout_rnn=0.0, Tmax=1000):
        super(chrono_LSTM, self).__init__()

        self.batch_first = batch_first
        self.tmax = Tmax
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
                            bias=bias, batch_first=batch_first, bidirectional=bidirectional, dropout=dropout_rnn)
        lstm_out_size = hidden_size*2 if bidirectional else hidden_size
        self.classifier = nn.Linear(lstm_out_size, nclasses)
        self.dropout = nn.Dropout(dropout)
        self._init_weights()
    
    def forward(self, input, hiddenState=None, cellState=None):
        x, _ = self.lstm(input)
        x = self.dropout(x)
        out = x[:, -1, :] if self.batch_first else x[-1]
        out = self.classifier(out)
        return out
    
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'bias' in name:
                if 'lstm.' in name:
                    n = param.nelement()
                    hidden_size = n // 4            
                    param.data.fill_(0)
                    # Generate uniform values for forget gate biases
                    forget_bias = torch.log(torch.nn.init.uniform_(param.data[0: hidden_size], 1, self.tmax - 1))
                    param.data[hidden_size: 2 * hidden_size] = forget_bias  # Forget gate biases
                    param.data[0: hidden_size] = -forget_bias

class chrono_ParaLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, nclasses, num_layers, device,
                 bidirectional=False, d_s=2, K=None, batch_first=False,
                 dropout=0.1, dropout_lstm=0.1, mlp_size=None,
                 rnn_layernorm=False, ffn_flag=True, init_flag=False, Tmax=1000):
        super(chrono_ParaLSTM, self).__init__()

        self.batch_first = batch_first
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.init_flag = init_flag
        self.d_s = d_s
        self.tmax = Tmax
        self.dropout = nn.Dropout(dropout)
        
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=batch_first,
                            dropout=dropout_lstm)
        self.fc = nn.Linear(hidden_size, nclasses)
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
        
        # for standard FFN
        self.ffn_flag = ffn_flag
        self.mlp_size = int(self.hidden_size // 2) if mlp_size is None else mlp_size
        if ffn_flag:
            self._init_ffn(dropout)
            
        # layer normalization
        self.layernorm_after_lstm = nn.LayerNorm(self.hidden_size)
        
    def _init_ffn(self, dropout):
        self.fc1 = nn.Linear(self.hidden_size, self.mlp_size)
        self.fc2 = nn.Linear(self.mlp_size, self.hidden_size)
        self.fc3 = nn.Linear(self.hidden_size, self.hidden_size)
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
            ################ chrono_init ################
            elif 'bias' in name:
                if 'lstm.' in name:
                    n = param.nelement()
                    hidden_size = n // 4            
                    param.data.fill_(0)
                    # Generate uniform values for forget gate biases
                    forget_bias = torch.log(torch.nn.init.uniform_(param.data[0: hidden_size], 1, self.tmax - 1))
                    param.data[hidden_size: 2 * hidden_size] = forget_bias  # Forget gate biases
                    param.data[0: hidden_size] = -forget_bias
    
    def _init_states(self, bsz):
        weight = next(self.parameters()).data
        hiddenState = weight.new_zeros((self.num_layers, bsz, self.hidden_size))
        cellState = weight.new_zeros((self.num_layers, bsz, self.hidden_size))

        return hiddenState, cellState
    
    def forward(self, input, hiddenState=None, cellState=None):
        if hiddenState is None or len(hiddenState) == 0:
            hiddenState, cellState = self._init_states(input.shape[0] if self.batch_first else input.shape[1])
        
        lstm_out, (hiddenState, cellState) = self.lstm(input, (hiddenState, cellState))
        lstm_out = self.dropout(lstm_out)
        lstm_out = self.layernorm_after_lstm(lstm_out)
        
        if self.ffn_flag:
            lstm_out = self.ffn_forward(lstm_out)
        
        lstm_out = self.dropout(lstm_out)
        lstm_out = lstm_out[:, -1, :] if self.batch_first else lstm_out[-1]
        out = self.fc(lstm_out)    

        return out
