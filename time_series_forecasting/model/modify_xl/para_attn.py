import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ParaAttn(nn.Module):
    def __init__(self, d_s, d_model, K=None, dropout=0, dropatt=0, 
                 pre_lnorm=False, init_flag=False):
        super(ParaAttn, self).__init__()

        self.n_head = int(d_model // d_s) if K is None else K
        self.d_model = d_model
        self.d_head = d_s
        self.dropout = dropout

        self.q_net = nn.Linear(d_model, self.n_head * self.d_head, bias=False)
        self.kv_net = nn.Linear(d_model, 2 * self.n_head * self.d_head, bias=False)
        
        self.init_flag = init_flag
        self.add_mask()

        self.drop = nn.Dropout(dropout)
        self.dropatt = nn.Dropout(dropatt)
        self.o_net = nn.Linear(self.n_head * self.d_head, d_model, bias=False)

        self.layer_norm = nn.LayerNorm(d_model)

        self.scale = 1 / (self.d_head ** 0.5)

        self.pre_lnorm = pre_lnorm
    
    def block_diag_mask(self, d_s, x, n):
        init = x.new_ones((x.shape[-1], x.shape[-1]))
        l = [init[i*d_s:(i+1)*d_s,(i)*d_s:(i+1)*d_s] for i in range(int(init.shape[0]/d_s))]
        y = torch.block_diag(*l)
        out = torch.cat([y for _ in range(n)])
        return out.to(device=x.device, dtype=x.dtype)
    
    def init_weight(self, param, num):
        K = self.n_head
        gamma_list = torch.randn(K, dtype=param.dtype, device=param.device)
        theta_list = torch.randn(K, dtype=param.dtype, device=param.device) * math.pi * 2
        blocks = [torch.tensor([[gamma_list[i]*math.cos(theta_list[i]), gamma_list[i]*math.sin(theta_list[i])],
                                    [gamma_list[i]*math.sin(theta_list[i])*(-1.0), gamma_list[i]*math.cos(theta_list[i])]]).contiguous() 
                    for i in range(K)]
        out = torch.block_diag(*blocks)
        if num > 1:
            for i in range(num - 1):
                out = torch.cat((out, self.init_weight(param, 1)), dim=0)
        return out
    
    def add_mask(self):
        if self.init_flag:
            self.q_net.weight.data = self.init_weight(self.q_net.weight, 1)
            assert self.q_net.weight.requires_grad == True
            
            self.kv_net.weight.data = self.init_weight(self.kv_net.weight, 2)
            assert self.kv_net.weight.requires_grad == True
            
        mask = self.block_diag_mask(self.d_head, self.q_net.weight, 1)
        self.q_net.weight.data.mul_(mask)
        self.q_net.weight.register_hook(lambda grad: grad.mul_(mask.to(grad.device)))
        
        mask_kv = self.block_diag_mask(self.d_head, self.kv_net.weight, 2)
        self.kv_net.weight.data.mul_(mask_kv)
        self.kv_net.weight.register_hook(lambda grad: grad.mul_(mask_kv.to(grad.device)))
        return
    
    def forward(self, h, pos_emb=None, attn_mask=None, mems=None):
        ##### multihead attention
        # [hlen x bsz x n_head x d_head]

        if pos_emb is not None:
            if pos_emb.dim() == 2:
                h = h + pos_emb.unsqueeze(1)
            else:
                h = h + pos_emb
        
        if mems is not None:
            c = torch.cat([mems, h], 0)
        else:
            c = h

        if self.pre_lnorm:
            ##### layer normalization
            c = self.layer_norm(c)

        head_q = self.q_net(h)
        head_k, head_v = torch.chunk(self.kv_net(c), 2, -1)

        head_q = head_q.view(h.size(0), h.size(1), self.n_head, self.d_head)
        head_k = head_k.view(c.size(0), c.size(1), self.n_head, self.d_head)
        head_v = head_v.view(c.size(0), c.size(1), self.n_head, self.d_head)

        # [qlen x klen x bsz x n_head]
        attn_score = torch.einsum('ibnd,jbnd->ijbn', (head_q, head_k))
        attn_score.mul_(self.scale)
        if attn_mask is not None and attn_mask.any().item():
            if attn_mask.dim() == 2:
                attn_score.masked_fill_(attn_mask[None,:,:,None], -float('inf'))
            elif attn_mask.dim() == 3:
                attn_score.masked_fill_(attn_mask[:,:,:,None], -float('inf'))

        # [qlen x klen x bsz x n_head]
        attn_prob = F.softmax(attn_score, dim=1)
        attn_prob = self.dropatt(attn_prob)

        # [qlen x klen x bsz x n_head] + [klen x bsz x n_head x d_head] -> [qlen x bsz x n_head x d_head]
        attn_vec = torch.einsum('ijbn,jbnd->ibnd', (attn_prob, head_v))
        attn_vec = attn_vec.contiguous().view(
            attn_vec.size(0), attn_vec.size(1), self.n_head * self.d_head)

        ##### linear projection
        attn_out = self.o_net(attn_vec)
        attn_out = self.drop(attn_out)

        if self.pre_lnorm:
            ##### residual connection
            output = h + attn_out
        else:
            ##### residual connection + layer normalization
            output = self.layer_norm(h + attn_out)

        return output

if __name__ == '__main__':
    m = ParaAttn(2, 10, init_flag=True)
    h = torch.randn(5, 3, 10).to(torch.float)
    o = m(h)
    print(m.q_net.weight)