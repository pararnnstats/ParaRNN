import torch
import torch.nn as nn
import math

class PytorchGRU(nn.Module):
    def __init__(self, input_size, hidden_size, nclasses, num_layers, device,
                 batch_first=False, bidirectional=False, is_shared_bidirectional=True,
                 bias=True, dropout=0.0, dropout_gru=0.0):
        super(PytorchGRU, self).__init__()

        self.batch_first = batch_first
        self.bidirectional = bidirectional
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
                          bias=bias, batch_first=batch_first, bidirectional=bidirectional, dropout=dropout_gru)
        gru_out_size = hidden_size*2 if bidirectional else hidden_size
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(gru_out_size, nclasses)
    
    def init_states(self, bsz):
        weight = next(self.parameters()).data
        D = 2 if self.bidirectional else 1
        hiddenState = weight.new_zeros((D*self.num_layers, bsz, self.hidden_size))
        return hiddenState
    
    def forward(self, input, hiddenState=None):
        batch_size = input.shape[0] if self.batch_first else input.shape[1]
        if hiddenState is None:
            hiddenState = self.init_states(batch_size)
        x, hiddenState = self.gru(input, hiddenState)
        x = self.dropout(x)
        out = x[:, -1, :] if self.batch_first else x[-1]
        out = self.fc(out)    
        return out
    
class ParaGRU_torch(nn.Module):
    def __init__(self, input_size, hidden_size, nclasses, num_layers, d_s=2, K=None,
                 batch_first=False, dropout=0.1, dropout_gru=0.1, mlp_size=None,
                 ffn_flag=True, init_flag=False, activation='relu', ffn_setting='2layers'):
        super(ParaGRU_torch, self).__init__()

        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.init_flag = init_flag
        self.d_s = d_s
        self.batch_first=batch_first
        self.activation = activation
        self.ffn_setting = ffn_setting
        
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=batch_first,
                            dropout=dropout_gru)

        self.fc = nn.Linear(hidden_size, nclasses)
        self.dropout = nn.Dropout(dropout)
        self._init_weights()
        
        # for standard FFN
        self.ffn_flag = ffn_flag
        self.mlp_size = int(self.hidden_size // 2) if mlp_size is None else mlp_size
        if ffn_flag:
            self._init_ffn(dropout)
            
        # layer normalization
        self.layernorm_after_gru = nn.LayerNorm(self.hidden_size)
        
    def _init_ffn(self, dropout):
        self.fc1 = nn.Linear(self.hidden_size, self.mlp_size)
        self.fc2 = nn.Linear(self.mlp_size, self.hidden_size)
        self.fc3 = nn.Linear(self.hidden_size, self.hidden_size)
        activation_map = {
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'leaky_relu': nn.LeakyReLU(),
            'sigmoid': nn.Sigmoid()
        }
        self.act = activation_map[self.activation]
        self.layernorm = nn.LayerNorm(self.hidden_size)
        self.dropout_ffn = nn.Dropout(dropout)
    
    
    def ffn_forward(self, x):
        gru_output = x
        if self.ffn_setting == '2layers':
            output = self.act(self.fc1(gru_output))
            output = self.dropout_ffn(self.fc2(output))
        elif self.ffn_setting == 'fc_act_dp':
            output = self.act(self.fc3(gru_output))
            output = self.dropout_ffn(output)
        else:
            raise NotImplementedError
        
        output = self.layernorm(output + gru_output)
        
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
                    param.data = self.init_complex(param, 3)
                param.data.mul_(self.block_diag_mask(self.d_s, param.data, 3))
                param.register_hook(lambda grad: grad.mul_(self.block_diag_mask(self.d_s, grad, 3)))
    
    def _init_states(self, bsz):
        weight = next(self.parameters()).data
        hiddenState = weight.new_zeros((self.num_layers, bsz, self.hidden_size))
        return hiddenState
    
    def forward(self, input, hiddenState=None):
        batch_size = input.shape[0] if self.batch_first else input.shape[1]
        
        if hiddenState is None or len(hiddenState) == 0:
            hiddenState = self._init_states(batch_size)
        gru_out, hiddenState = self.gru(input, hiddenState)
        gru_out = self.dropout(gru_out)
        # gru_out = self.layernorm_after_gru(gru_out)
        
        if self.ffn_flag:
            gru_out = self.ffn_forward(gru_out)
        gru_out = gru_out[:, -1, :] if self.batch_first else gru_out[-1] 
        out = self.fc(gru_out)    

        return out

class chrono_GRU(nn.Module):
    def __init__(self, input_size, hidden_size, nclasses, num_layers, device,
                 batch_first=False, bidirectional=False, is_shared_bidirectional=True,
                 bias=True, dropout=0.0, dropout_gru=0.0, Tmax=1000):
        super(chrono_GRU, self).__init__()

        self.batch_first = batch_first
        self.bidirectional = bidirectional
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
                          bias=bias, batch_first=batch_first, bidirectional=bidirectional, dropout=dropout_gru)
        gru_out_size = hidden_size*2 if bidirectional else hidden_size
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(gru_out_size, nclasses)
        self.tmax = Tmax
        self._init_weights()
    
    def init_states(self, bsz):
        weight = next(self.parameters()).data
        D = 2 if self.bidirectional else 1
        hiddenState = weight.new_zeros((D*self.num_layers, bsz, self.hidden_size))
        return hiddenState
    
    def forward(self, input, hiddenState=None):
        batch_size = input.shape[0] if self.batch_first else input.shape[1]
        if hiddenState is None:
            hiddenState = self.init_states(batch_size)
        x, hiddenState = self.gru(input, hiddenState)
        x = self.dropout(x)
        out = x[:, -1, :] if self.batch_first else x[-1]
        out = self.fc(out)    
        return out
    
    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'bias' in name:
                if 'gru.' in name:
                    n = param.nelement()
                    hidden_size = n // 3            
                    param.data.fill_(0)
                    # Generate uniform values for forget gate biases
                    update_bias = torch.log(torch.nn.init.uniform_(param.data[0: hidden_size], 1, self.tmax - 1))
                    param.data[hidden_size: 2 * hidden_size] = update_bias  # Forget gate biases

class chrono_ParaGRU(nn.Module):
    def __init__(self, input_size, hidden_size, nclasses, num_layers, d_s=2, K=None,
                 batch_first=False, dropout=0.1, dropout_gru=0.1, mlp_size=None,
                 ffn_flag=True, init_flag=False, activation='relu', ffn_setting='2layers', Tmax=1000):
        super(chrono_ParaGRU, self).__init__()

        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.init_flag = init_flag
        self.d_s = d_s
        self.batch_first=batch_first
        self.activation = activation
        self.ffn_setting = ffn_setting
        
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=batch_first,
                            dropout=dropout_gru)

        self.fc = nn.Linear(hidden_size, nclasses)
        self.dropout = nn.Dropout(dropout)
        self.tmax = Tmax
        self._init_weights()
        
        # for standard FFN
        self.ffn_flag = ffn_flag
        self.mlp_size = int(self.hidden_size // 2) if mlp_size is None else mlp_size
        if ffn_flag:
            self._init_ffn(dropout)
            
        # layer normalization
        self.layernorm_after_gru = nn.LayerNorm(self.hidden_size)
        
    def _init_ffn(self, dropout):
        self.fc1 = nn.Linear(self.hidden_size, self.mlp_size)
        self.fc2 = nn.Linear(self.mlp_size, self.hidden_size)
        self.fc3 = nn.Linear(self.hidden_size, self.hidden_size)
        activation_map = {
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'leaky_relu': nn.LeakyReLU(),
            'sigmoid': nn.Sigmoid()
        }
        self.act = activation_map[self.activation]
        self.layernorm = nn.LayerNorm(self.hidden_size)
        self.dropout_ffn = nn.Dropout(dropout)
    
    def ffn_forward(self, x):
        gru_output = x
        if self.ffn_setting == '2layers':
            output = self.act(self.fc1(gru_output))
            output = self.dropout_ffn(self.fc2(output))
        elif self.ffn_setting == 'fc_act_dp':
            output = self.act(self.fc3(gru_output))
            output = self.dropout_ffn(output)
        else:
            raise NotImplementedError
        
        output = self.layernorm(output + gru_output)
        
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
                    param.data = self.init_complex(param, 3)
                param.data.mul_(self.block_diag_mask(self.d_s, param.data, 3))
                param.register_hook(lambda grad: grad.mul_(self.block_diag_mask(self.d_s, grad, 3)))
            ################ chrono_init ################
            elif 'bias' in name:
                if 'gru.' in name:
                    n = param.nelement()
                    hidden_size = n // 3            
                    param.data.fill_(0)
                    update_bias = torch.log(torch.nn.init.uniform_(param.data[0: hidden_size], 1, self.tmax - 1))
                    param.data[hidden_size: 2 * hidden_size] = update_bias  # Forget gate biases
    
    def _init_states(self, bsz):
        weight = next(self.parameters()).data
        hiddenState = weight.new_zeros((self.num_layers, bsz, self.hidden_size))
        return hiddenState
    
    def forward(self, input, hiddenState=None):
        batch_size = input.shape[0] if self.batch_first else input.shape[1]
        
        if hiddenState is None or len(hiddenState) == 0:
            hiddenState = self._init_states(batch_size)
        gru_out, hiddenState = self.gru(input, hiddenState)
        gru_out = self.dropout(gru_out)
        
        if self.ffn_flag:
            gru_out = self.ffn_forward(gru_out)
        gru_out = gru_out[:, -1, :] if self.batch_first else gru_out[-1] 
        out = self.fc(gru_out)    

        return out
