import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalConv1d(nn.Conv1d):
    """1D Causal Convolution Layer (no future leakage)"""

    def forward(self, x):
        pad = (self.kernel_size[0] - 1) * self.dilation[0]
        x = F.pad(x, (pad, 0))
        return super().forward(x)


class TemporalBlock(nn.Module):
    def __init__(self, n_in, n_out, kernel_size, stride, dilation, dropout=0.2):
        super(TemporalBlock, self).__init__()

        self.conv1 = CausalConv1d(
            n_in, n_out, kernel_size, stride=stride, dilation=dilation
        )
        self.bn1 = nn.BatchNorm1d(n_out)
        # self.act1 = RobustSimplePLA(n_out)
        self.act1 = nn.PReLU(num_parameters=n_out)
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = CausalConv1d(
            n_out, n_out, kernel_size, stride=stride, dilation=dilation
        )
        self.bn2 = nn.BatchNorm1d(n_out)
        # self.act2 = RobustSimplePLA(n_out)
        self.act2 = nn.PReLU(num_parameters=n_out)
        self.drop2 = nn.Dropout(dropout)

        self.downsample = nn.Conv1d(n_in, n_out, 1) if n_in != n_out else None
        # self.final_act = RobustSimplePLA(n_out)
        self.final_act = nn.PReLU(num_parameters=n_out)
        self.init_weights()

    def init_weights(self):
        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_in", nonlinearity="linear")
        nn.init.kaiming_normal_(self.conv2.weight, mode="fan_in", nonlinearity="linear")

    def forward(self, x):
        res = x if self.downsample is None else self.downsample(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)
        out = self.drop1(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.act2(out)
        out = self.drop2(out)
        return self.final_act(out + res)


class TcnAutoencoder(nn.Module):
    def __init__(
        self,
        inputDim,
        hiddenCh,
        embedDim,
        kernel_size=3,
        dilationBase=2,
        dropout=0.2,
    ):
        super().__init__()

        # --- ENCODER ---
        enc_layers = []
        for i in range(len(hiddenCh)):
            n_in = inputDim if i == 0 else hiddenCh[i - 1]
            n_out = hiddenCh[i]
            dilation = dilationBase**i

            enc_layers.append(
                TemporalBlock(
                    n_in,
                    n_out,
                    kernel_size,
                    stride=1,
                    dilation=dilation,
                    dropout=dropout,
                )
            )
        self.encoder = nn.Sequential(*enc_layers)
        self.projection = nn.Conv1d(hiddenCh[-1], embedDim, kernel_size=1)

        # --- 3. DECODER ---
        dec_layers = []
        dec_channels = hiddenCh[::-1]

        dec_layers.append(
            TemporalBlock(embedDim, dec_channels[0], kernel_size, 1, 1, dropout)
        )

        for i in range(1, len(dec_channels)):
            dilation = dilationBase**i
            dec_layers.append(
                TemporalBlock(
                    dec_channels[i - 1],
                    dec_channels[i],
                    kernel_size,
                    1,
                    dilation,
                    dropout,
                )
            )

        self.decoder = nn.Sequential(*dec_layers)
        self.recon_layer = nn.Conv1d(dec_channels[-1], inputDim, kernel_size=1)

    def forward(self, x):
        # Standard TCN Flow
        feat = self.encoder(x)
        latent = self.projection(feat)
        dec_feat = self.decoder(latent)
        recon = self.recon_layer(dec_feat)

        return recon, latent

    def get_anomaly_score(self, x):
        recon, latent = self.forward(x)
        recon_error = torch.mean((x - recon) ** 2, dim=1)  # (B, L)
        latent_norm = torch.mean(latent**2, dim=1)  # (B, L)

        # Combined score
        score = recon_error + latent_norm
        return score
