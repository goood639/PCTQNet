import torch
import torch.nn as nn


class PhaseCalibration(nn.Module):
    def __init__(
        self,
        enc_in,
        seq_len,
        hidden_channels=8,
        kernel_size=5,
        eps=1e-6,
        use_phase_features=True,
        phase_transform='hilbert'
    ):
        super(PhaseCalibration, self).__init__()
        if kernel_size % 2 != 1:
            raise ValueError(f"kernel_size should be odd, got {kernel_size}.")
        if phase_transform not in {'hilbert', 'fourier', 'wavelet'}:
            raise ValueError(f"phase_transform should be one of ['hilbert', 'fourier', 'wavelet'], got {phase_transform}.")

        self.enc_in = enc_in
        self.seq_len = seq_len
        self.eps = eps
        self.use_phase_features = use_phase_features
        self.phase_transform = phase_transform
        self.template = nn.Parameter(torch.zeros(1, enc_in, seq_len), requires_grad=True)

        self.phase_net = nn.Sequential(
            nn.Conv1d(
                in_channels=6,
                out_channels=hidden_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2
            ),
            nn.GELU(),
            nn.Conv1d(
                in_channels=hidden_channels,
                out_channels=1,
                kernel_size=kernel_size,
                padding=kernel_size // 2
            )
        )
    @staticmethod
    def analytic_signal(x):
        freq = torch.fft.fft(x, dim=-1)
        h = torch.zeros(x.size(-1), device=x.device, dtype=x.dtype)
        if x.size(-1) % 2 == 0:
            h[0] = 1
            h[x.size(-1) // 2] = 1
            h[1:x.size(-1) // 2] = 2
        else:
            h[0] = 1
            h[1:(x.size(-1) + 1) // 2] = 2
        return torch.fft.ifft(freq * h.view(*([1] * (x.ndim - 1)), -1), dim=-1)

    @staticmethod
    def fourier_signal(x):
        return torch.fft.rfft(x, dim=-1)

    @staticmethod
    def wavelet_signal(x):
        coeffs, _ = PhaseCalibration.haar_dwt(x)
        return coeffs

    @staticmethod
    def haar_dwt(x, levels=3):
        current = x
        details = []
        detail_lengths = []
        scale = 2 ** -0.5

        for _ in range(levels):
            if current.size(-1) < 2:
                break
            if current.size(-1) % 2 == 1:
                current = torch.cat([current, current[..., -1:]], dim=-1)

            even = current[..., 0::2]
            odd = current[..., 1::2]
            approx = (even + odd) * scale
            detail = (even - odd) * scale
            details.append(detail)
            detail_lengths.append(detail.size(-1))
            current = approx

        coeffs = torch.cat([current] + details[::-1], dim=-1)
        return coeffs, detail_lengths

    @staticmethod
    def inverse_haar_dwt(coeffs, detail_lengths, original_len):
        approx_len = coeffs.size(-1) - sum(detail_lengths)
        current = coeffs[..., :approx_len]
        cursor = approx_len
        scale = 2 ** -0.5

        for detail_len in detail_lengths[::-1]:
            detail = coeffs[..., cursor:cursor + detail_len]
            cursor += detail_len
            even = (current + detail) * scale
            odd = (current - detail) * scale
            restored = torch.empty(
                *current.shape[:-1],
                current.size(-1) * 2,
                device=current.device,
                dtype=current.dtype
            )
            restored[..., 0::2] = even
            restored[..., 1::2] = odd
            current = restored

        return current[..., :original_len]

    def transform_signal(self, x):
        if self.phase_transform == 'hilbert':
            return self.analytic_signal(x)
        if self.phase_transform == 'fourier':
            return self.fourier_signal(x)
        return self.wavelet_signal(x)

    def compute_gate(self, zx, zt):
        ax = torch.abs(zx).clamp_min(self.eps)
        at = torch.abs(zt).clamp_min(self.eps)

        phix = torch.angle(zx)
        phit = torch.angle(zt)
        if self.use_phase_features:
            x_phase_cos = torch.cos(phix)
            x_phase_sin = torch.sin(phix)
            t_phase_cos = torch.cos(phit)
            t_phase_sin = torch.sin(phit)
        else:
            x_phase_cos = torch.zeros_like(ax)
            x_phase_sin = torch.zeros_like(ax)
            t_phase_cos = torch.zeros_like(at)
            t_phase_sin = torch.zeros_like(at)

        feat = torch.stack([
            torch.log(ax),
            torch.log(at),
            x_phase_cos,
            x_phase_sin,
            t_phase_cos,
            t_phase_sin
        ], dim=2)
        signal_shape = zx.shape
        feat = feat.view(signal_shape[0] * signal_shape[1], 6, signal_shape[2])

        return torch.sigmoid(self.phase_net(feat)).view(signal_shape)

    def forward(self, x):
        template = self.template.expand(x.size(0), -1, -1)

        if self.phase_transform == 'fourier':
            zx = self.fourier_signal(x)
            zt = self.fourier_signal(template)
            gate = self.compute_gate(zx, zt)
            calibrated_freq = zx + gate * (zt - zx)
            return torch.fft.irfft(calibrated_freq, n=x.size(-1), dim=-1)

        if self.phase_transform == 'wavelet':
            zx, detail_lengths = self.haar_dwt(x)
            zt, _ = self.haar_dwt(template)
            gate = self.compute_gate(torch.complex(zx, torch.zeros_like(zx)), torch.complex(zt, torch.zeros_like(zt)))
            calibrated_coeffs = zx + gate.real * (zt - zx)
            return self.inverse_haar_dwt(calibrated_coeffs, detail_lengths, x.size(-1))

        zx = self.transform_signal(x)
        zt = self.transform_signal(template)
        gate = self.compute_gate(zx, zt)
        return x + gate * (template - x)


class CycleAwareTimePrior(nn.Module):
    def __init__(
        self,
        cycle_len,
        pred_len,
        enc_in,
        d_model,
        hidden_dim=128,
        kernel_size=3,
        dropout=0.0,
        gate_bias=-2.9444,
        use_future_embedding=True,
        use_gate=True
    ):
        super(CycleAwareTimePrior, self).__init__()
        self.cycle_len = cycle_len
        self.pred_len = pred_len
        self.hidden_dim = hidden_dim
        self.use_future_embedding = use_future_embedding
        self.use_gate = use_gate

        if self.use_future_embedding:
            self.cycle_embedding = nn.Embedding(cycle_len, d_model)
        else:
            self.step_embedding = nn.Parameter(torch.zeros(1, pred_len, d_model), requires_grad=True)
        self.input_proj = nn.Linear(d_model, hidden_dim)
        self.temporal_conv = nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2
        )
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(hidden_dim, enc_in)
        self.prior_net = nn.Sequential(
            self.input_proj,
            self.activation,
            self.dropout
        )
        if self.use_gate:
            self.prior_gate = nn.Parameter(torch.full((1, 1, enc_in), gate_bias), requires_grad=True)

        if self.use_future_embedding:
            nn.init.xavier_normal_(self.cycle_embedding.weight)
        else:
            nn.init.xavier_normal_(self.step_embedding)
        nn.init.xavier_normal_(self.input_proj.weight)
        nn.init.xavier_normal_(self.temporal_conv.weight)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, cycle_index):
        if self.use_future_embedding:
            future_index = (
                cycle_index.long().view(-1, 1)
                + torch.arange(self.pred_len, device=cycle_index.device).view(1, -1)
            ) % self.cycle_len
            prior_input = self.cycle_embedding(future_index)
        else:
            prior_input = self.step_embedding.expand(cycle_index.size(0), -1, -1)

        prior = self.prior_net(prior_input)
        prior = self.temporal_conv(prior.transpose(1, 2)).transpose(1, 2)
        prior = self.activation(prior)
        prior = self.dropout(prior)
        prior = self.output_proj(prior)
        if self.use_gate:
            return torch.sigmoid(self.prior_gate) * prior
        return prior


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.cycle_len = configs.cycle
        self.model_type = configs.model_type
        self.d_model = configs.d_model
        self.dropout = configs.dropout
        self.use_revin = configs.use_revin

        self.use_tq = getattr(configs, 'use_tq', 1) == 1
        self.channel_aggre = getattr(configs, 'channel_aggre', 1) == 1
        self.use_phase_calibration = getattr(configs, 'use_phase_calibration', 1) == 1
        self.use_phase_features = getattr(configs, 'use_phase_features', 1) == 1
        self.phase_transform = getattr(configs, 'phase_transform', 'hilbert')
        self.use_cycle_time_prior = getattr(configs, 'use_cycle_prior', 1) == 1
        self.use_cycle_future_embedding = getattr(configs, 'use_cycle_future_embedding', 1) == 1
        self.use_cycle_prior_gate = getattr(configs, 'use_cycle_prior_gate', 1) == 1

        if self.use_tq:
            self.temporalQuery = torch.nn.Parameter(torch.zeros(self.cycle_len, self.enc_in), requires_grad=True)

        if self.use_phase_calibration:
            self.phaseCalibration = PhaseCalibration(
                self.enc_in,
                self.seq_len,
                use_phase_features=self.use_phase_features,
                phase_transform=self.phase_transform
            )

        if self.channel_aggre:
            self.channelAggregator = nn.MultiheadAttention(embed_dim=self.seq_len, num_heads=4, batch_first=True, dropout=0.5)

        self.input_proj = nn.Linear(self.seq_len, self.d_model)

        if self.use_cycle_time_prior:
            self.cycleTimePrior = CycleAwareTimePrior(
                cycle_len=self.cycle_len,
                pred_len=self.pred_len,
                enc_in=self.enc_in,
                d_model=self.d_model,
                hidden_dim=getattr(configs, 'cycle_prior_hidden', 128),
                kernel_size=getattr(configs, 'cycle_prior_kernel', 3),
                dropout=self.dropout,
                gate_bias=getattr(configs, 'cycle_prior_gate_bias', -2.9444),
                use_future_embedding=self.use_cycle_future_embedding,
                use_gate=self.use_cycle_prior_gate
            )

        self.model = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
        )

        self.output_proj = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model, self.pred_len)
        )


    def forward(self, x, cycle_index, x_mark_enc=None):

        # instance norm
        if self.use_revin:
            seq_mean = torch.mean(x, dim=1, keepdim=True)
            seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
            x = (x - seq_mean) / torch.sqrt(seq_var)

        # b,s,c -> b,c,s
        x_input = x.permute(0, 2, 1)
        if self.use_tq:
            gather_index = (cycle_index.view(-1, 1) + torch.arange(self.seq_len, device=cycle_index.device).view(1, -1)) % self.cycle_len
            query_input = self.temporalQuery[gather_index].permute(0, 2, 1)  # (b, c, s)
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

        input = self.input_proj(x_input+channel_information)

        hidden = self.model(input)

        output = self.output_proj(hidden+input).permute(0, 2, 1)

        if self.use_cycle_time_prior:
            output = output + self.cycleTimePrior(cycle_index)

        # instance denorm
        if self.use_revin:
            output = output * torch.sqrt(seq_var) + seq_mean

        return output
