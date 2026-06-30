import torch
import torch.nn as nn
import math

class TimeEmbedding(nn.Module):
    """Embeds time step t into vector representation."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.linear1 = nn.Linear(dim // 4, dim)
        self.act = nn.SiLU()
        self.linear2 = nn.Linear(dim, dim)

    def forward(self, t):
        half_dim = self.dim // 8
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        emb = self.linear1(emb)
        emb = self.act(emb)
        emb = self.linear2(emb)
        return emb

class ConditionalDiffusionUNet(nn.Module):
    """
    Time-conditioned and input-conditioned (cloudy image conditioned) UNet 
    used for cloud removal via Denoising Diffusion.
    """
    def __init__(self, in_channels=6, out_channels=3, time_emb_dim=256):
        super().__init__()
        # In diffusion cloud removal, we concatenate the noisy clear image (3 ch)
        # with the conditioning cloudy image (3 ch) as input. Hence, in_channels = 6.
        self.time_embed = TimeEmbedding(time_emb_dim)
        
        # Simple encoder-decoder layers with time injection
        self.init_conv = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        
        self.down1 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)
        self.time_line1 = nn.Linear(time_emb_dim, 128)
        
        self.down2 = nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1)
        self.time_line2 = nn.Linear(time_emb_dim, 256)
        
        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
        
        self.out_conv = nn.Conv2d(64, out_channels, kernel_size=3, padding=1)
        self.act = nn.SiLU()

    def forward(self, x, t, condition):
        """
        x: noisy clear image tensor (B, 3, H, W)
        t: timestep tensor (B,)
        condition: cloudy image tensor (B, 3, H, W)
        """
        # Concatenate noisy image and cloudy condition
        inp = torch.cat([x, condition], dim=1) # (B, 6, H, W)
        
        t_emb = self.time_embed(t) # (B, time_emb_dim)
        
        h1 = self.act(self.init_conv(inp))
        
        # Down 1
        h2 = self.act(self.down1(h1))
        h2 = h2 + self.time_line1(t_emb)[:, :, None, None]
        
        # Down 2
        h3 = self.act(self.down2(h2))
        h3 = h3 + self.time_line2(t_emb)[:, :, None, None]
        
        # Up 1
        h_up1 = self.act(self.up1(h3)) + h2
        
        # Up 2
        h_up2 = self.act(self.up2(h_up1)) + h1
        
        return torch.tanh(self.out_conv(h_up2))
