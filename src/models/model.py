import torch
import torch.nn as nn

class LSTMAutoencoder(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, latent_size=16, num_layers=1):
        super().__init__()
        self.encoder = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.enc2lat = nn.Linear(hidden_size, latent_size)
        self.lat2dec = nn.Linear(latent_size, hidden_size)
        self.decoder = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.out = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: (B, T, 1)
        enc_out, (h, c) = self.encoder(x)
        z = self.enc2lat(enc_out[:, -1, :])
        h0 = torch.tanh(self.lat2dec(z)).unsqueeze(0)
        c0 = torch.zeros_like(h0)
        dec_out, _ = self.decoder(x, (h0, c0))
        y = self.out(dec_out)
        return y

def reconstruction_error(y_true, y_pred):
    return ((y_true - y_pred)**2).mean(dim=(1,2))
