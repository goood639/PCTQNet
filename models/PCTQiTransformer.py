import torch.nn as nn

from models.iTransformer import Model as ITransformerBackbone
from models.PCTQPlugin import CyclePriorPlugin, PCTQAttentionPlugin


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.pctq_attn = PCTQAttentionPlugin(configs)
        self.backbone = ITransformerBackbone(configs)
        self.cycle_prior = CyclePriorPlugin(configs)

    def forward(self, x, cycle_index, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        x = self.pctq_attn(x, cycle_index)
        output = self.backbone(x, x_mark_enc, x_dec, x_mark_dec, mask)
        return self.cycle_prior(output, cycle_index)
