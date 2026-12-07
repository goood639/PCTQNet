import torch
import torch.nn as nn

from models.PCTQNet import CycleAwareTimePrior, PhaseCalibration


class PCTQAttentionPlugin(nn.Module):
    def __init__(self, configs):
        super(PCTQAttentionPlugin, self).__init__()
        self.seq_len = configs.seq_len
        self.enc_in = configs.enc_in
        self.cycle_len = configs.cycle

        self.use_tq = getattr(configs, 'use_tq', 1) == 1
        self.channel_aggre = getattr(configs, 'channel_aggre', 1) == 1
        self.use_phase_calibration = getattr(configs, 'use_phase_calibration', 1) == 1
        self.use_phase_features = getattr(configs, 'use_phase_features', 1) == 1

        if self.use_tq:
            self.temporalQuery = nn.Parameter(torch.zeros(self.cycle_len, self.enc_in), requires_grad=True)
        if self.use_phase_calibration:
            self.phaseCalibration = PhaseCalibration(
                self.enc_in,
                self.seq_len,
                use_phase_features=self.use_phase_features,
                phase_transform=getattr(configs, 'phase_transform', 'hilbert')
            )
        if self.channel_aggre:
            self.channelAggregator = nn.MultiheadAttention(
                embed_dim=self.seq_len,
                num_heads=4,
                batch_first=True,
                dropout=0.5
            )

    @property
    def enabled(self):
        return self.use_tq or self.channel_aggre

    def forward(self, x, cycle_index):
        if not self.enabled:
            return x

        x_input = x.permute(0, 2, 1)
        if self.use_tq:
            gather_index = (
                cycle_index.view(-1, 1)
                + torch.arange(self.seq_len, device=cycle_index.device).view(1, -1)
            ) % self.cycle_len
            query_input = self.temporalQuery[gather_index].permute(0, 2, 1)
        else:
            query_input = x_input

        if self.channel_aggre:
            if self.use_phase_calibration:
                x_kv = self.phaseCalibration(x_input)
            else:
                x_kv = x_input
            channel_information = self.channelAggregator(query=query_input, key=x_kv, value=x_kv)[0]
        elif self.use_tq:
            channel_information = query_input
        else:
            channel_information = 0

        return x + channel_information.permute(0, 2, 1)


class CyclePriorPlugin(nn.Module):
    def __init__(self, configs):
        super(CyclePriorPlugin, self).__init__()
        self.use_cycle_prior = getattr(configs, 'use_cycle_prior', 1) == 1
        if self.use_cycle_prior:
            self.prior = CycleAwareTimePrior(
                cycle_len=configs.cycle,
                pred_len=configs.pred_len,
                enc_in=configs.enc_in,
                d_model=configs.d_model,
                hidden_dim=getattr(configs, 'cycle_prior_hidden', 128),
                kernel_size=getattr(configs, 'cycle_prior_kernel', 3),
                dropout=configs.dropout,
                gate_bias=getattr(configs, 'cycle_prior_gate_bias', -2.9444)
            )

    def forward(self, output, cycle_index):
        if self.use_cycle_prior:
            return output + self.prior(cycle_index)
        return output
