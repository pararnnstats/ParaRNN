"""Models used in the adding experiments."""
from .lstm_model import PytorchLSTM, ParaLSTM
from .gru_model import PytorchGRU, ParaGRU


def build_model(config, device):
    models = {
        'pytorch_lstm': PytorchLSTM,
        'paralstm': ParaLSTM,
        'pytorch_gru': PytorchGRU,
        'paragru_no_ffn_torch': ParaGRU,
    }
    cls = models[config.model]
    common = (config.input_size, config.hidden_size, config.nclasses,
              config.num_layers, config.update_nonlinearity, config.dropout_rnn, config.dropout)
    if config.model.startswith('pytorch'):
        return cls(*common)
    return cls(*common, config.d_s, config.K, config.mlp_size,
               config.rnn_layernorm, device, False, config.init_flag)
