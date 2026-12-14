import torch
import torch.nn as nn
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT_DIR))

from model.modify_xl.embed import DataEmbedding, PositionalEmbedding
from model.modify_xl.decoder import RelPartialLearnableDecoderLayer
from model.modify_xl.block_recurrent_component import BlockRecurrentLayer

class TransformerXL(nn.Module):
    def __init__(self, n_layer, n_head, d_model, d_head, d_inner, c_in, c_out,
                 dropout, dropatt, pre_lnorm=False,
                 seq_len=None, ext_len=None, mem_len=None, pred_len=None, 
                 same_length=False, device='cuda',
                 pos_enc=False, temp_enc=True, embed='fixed', freq='h',
                 recurrent_layer=1, d_state=None, n_state=None, n_chunks=None,
                 para_flag=False, d_s=2, para_init_flag=False, all_recurrent=False):
        super(TransformerXL, self).__init__()

        self.n_layer = n_layer
        self.n_head = n_head
        self.d_model = d_model
        self.d_head = d_head 
        self.d_inner = d_inner
        self.c_in = c_in
        self.c_out = c_out
        self.device = device
        
        self.drop = nn.Dropout(dropout)

        self.token_embed = DataEmbedding(self.c_in, self.d_model, temp_enc, embed_type=embed, freq=freq, dropout=dropout)

        self.pred_len = pred_len
        self.seq_len = seq_len
        self.mem_len = mem_len
        self.ext_len = ext_len
        self.max_klen = seq_len + mem_len

        self.same_length = same_length

        self.layers = nn.ModuleList()

        self.recurrent_layer = recurrent_layer
        self.all_recurrent = all_recurrent
        for i in range(n_layer):
            if self.all_recurrent or i == recurrent_layer:
                self.layers.append(
                    BlockRecurrentLayer(n_head, d_model, d_head, d_inner, dropout,
                                        d_state, n_state, n_chunks, para_flag, d_s, init_flag=para_init_flag)
                )
            else:
                self.layers.append(
                    RelPartialLearnableDecoderLayer(
                        n_head, d_model, d_head, d_inner, dropout,
                        seq_len=seq_len, ext_len=ext_len, mem_len=mem_len,
                        dropatt=dropatt, pre_lnorm=pre_lnorm))
      

        self.projection = nn.Linear(self.d_model, self.c_out)
        
        self._create_params()
    
    def _create_params(self):
        self.pos_emb = PositionalEmbedding(self.d_model)
        # parameters for embedding learning 
        self.r_w_bias = nn.Parameter(torch.Tensor(self.n_head, self.d_head))
        self.r_r_bias = nn.Parameter(torch.Tensor(self.n_head, self.d_head))

    def reset_length(self, pred_len, ext_len, mem_len):
        self.pred_len = pred_len
        self.mem_len = mem_len
        self.ext_len = ext_len
    
    def init_mems(self, bsz=None):
        '''
        save space for mems - list whose index refers to the depth of network
        '''
        if self.mem_len > 0:
            mems = []
            param = next(self.parameters())
            for i in range(self.n_layer+1): 
                empty = torch.empty(0, dtype=param.dtype, device=param.device)
                mems.append(empty)

            return mems
        else:
            return None
    
    
    def _update_mems(self, hids, mems, qlen, mlen):
        # does not deal with None
        if mems is None: return None

        # mems is not None
        assert len(hids) == len(mems), 'len(hids) != len(mems)'

        # There are `mlen + qlen` steps that can be cached into mems
        # For the next step, the last `ext_len` of the `qlen` tokens
        # will be used as the extended context. Hence, we only cache
        # the tokens from `mlen + qlen - self.ext_len - self.mem_len`
        # to `mlen + qlen - self.ext_len`.
        '''
        current data: mlen + qlen;
        if exten_len > 0, which means the last 'ext_len' of the current qlen token 
        will appear in the next q_len token, so there is no need to store them as new mem;
        new men can also include last mem
        '''

        with torch.no_grad():
            new_mems = []
            # exclude ext_len part as it will repeat in the next one
            end_idx = mlen + max(0, qlen - 0 - self.ext_len)
            beg_idx = max(0, end_idx - self.mem_len)
            for i in range(len(hids)):
                cat = torch.cat([mems[i], hids[i]], dim=0)
                new_mems.append(cat[beg_idx:end_idx].detach())
        
        return new_mems     
    
    def _forward(self, dec_inp, mems=None):
        # dec_inp: [qlen, bsz, c_in]
        qlen, bsz, _ = dec_inp.size()
        
        embed = self.token_embed(dec_inp)

        mlen = mems[0].size(0) if mems is not None else 0
        klen = mlen + qlen

        dec_attn_mask = None
        all_ones = torch.ones(size=(qlen, klen), dtype=torch.bool, device=dec_inp.device)
        if self.same_length:
            mask_len = klen - self.mem_len
            if mask_len > 0:
                mask_shift_len = qlen - mask_len
            else:
                mask_shift_len = qlen
            dec_attn_mask = (torch.triu(all_ones, diagonal=1+mlen)
                    + torch.tril(all_ones, diagonal=-mask_shift_len))[:, :, None] # -1
        else:
            dec_attn_mask = torch.triu(
                all_ones, diagonal=1+mlen)[:,:,None]
        
        hids = []

        # default
        # pos_seq = [klen-1, klen-2, ...., 0] -> pos in conventional PE
        pos_seq = torch.arange(klen-1, -1, -1.0, device=dec_inp.device, 
                                dtype=embed.dtype) 
        pos_emb = self.pos_emb(pos_seq)

        core_out = self.drop(embed)
        pos_emb = self.drop(pos_emb)

        hids.append(core_out)
        for i, layer in enumerate(self.layers):
            mems_i = None if mems is None else mems[i]
        
            if self.all_recurrent or i == self.recurrent_layer:
                core_out = layer(core_out, pos_emb, dec_attn_mask=dec_attn_mask, mems=mems_i)
            else:
                core_out = layer(core_out, pos_emb, self.r_w_bias,
                        self.r_r_bias, dec_attn_mask=dec_attn_mask, mems=mems_i)
            hids.append(core_out)
        
        core_out = self.drop(core_out)

        new_mems = self._update_mems(hids, mems, qlen, mlen)

        return core_out, new_mems
    
    def forward(self, data, *mems):
        # nn.DataParallel does not allow size(0) tensors to be broadcasted.
        # So, have to initialize size(0) mems inside the model forward.
        # Moreover, have to return new_mems to allow nn.DataParallel to piece
        # them together.
        data = data.permute(2, 0, 1)
        _, bsz, _ = data.size()

        if not mems: 
            mems = self.init_mems()


        hidden, new_mems = self._forward(data, mems=mems)
        pred = self.projection(hidden)[-1]

        return pred, new_mems


if __name__ == '__main__':
    model = TransformerXL(n_layer=3, n_head=8, d_model=512, d_head=64, d_inner=2048, c_in=7, c_out=7,
                    dropout=0.05, dropatt=0.05, pre_lnorm=False,
                    seq_len=48, ext_len=12, mem_len=24, pred_len=24, 
                    same_length=False, device='cuda:2',
                    recurrent_layer=1, d_state=512, n_state=512, n_chunks=2)
    
    device = torch.device('cuda:2')
    model = model.to(device)
    
    input = torch.randn(48, 2, 1).to(dtype=torch.float, device=device)
    model(input, input)