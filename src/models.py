"""
Model definitions — must stay byte-for-byte identical in architecture to what was
trained on Kaggle, or load_state_dict() will fail with shape-mismatch errors.
"""
import torch
import torch.nn as nn


class ResnetBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3), nn.InstanceNorm2d(dim), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3), nn.InstanceNorm2d(dim),
        )

    def forward(self, x):
        return x + self.block(x)


class EPIResnetGenerator(nn.Module):
    """ResNet-9 generator with edge-prior double injection (EPI)."""
    def __init__(self, input_nc=3, output_nc=3, edge_nc=3, ngf=64, n_blocks=9):
        super().__init__()
        self.enc_in = nn.Sequential(
            nn.ReflectionPad2d(3), nn.Conv2d(input_nc + edge_nc, ngf, 7),
            nn.InstanceNorm2d(ngf), nn.ReLU(True),
        )
        self.down = nn.Sequential(
            nn.Conv2d(ngf, ngf * 2, 3, stride=2, padding=1), nn.InstanceNorm2d(ngf * 2), nn.ReLU(True),
            nn.Conv2d(ngf * 2, ngf * 4, 3, stride=2, padding=1), nn.InstanceNorm2d(ngf * 4), nn.ReLU(True),
        )
        self.res_blocks = nn.Sequential(*[ResnetBlock(ngf * 4) for _ in range(n_blocks)])
        self.up = nn.Sequential(
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(ngf * 2), nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 2, ngf, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(ngf), nn.ReLU(True),
        )
        self.dec_out = nn.Sequential(
            nn.ReflectionPad2d(3), nn.Conv2d(ngf + edge_nc, output_nc, 7), nn.Tanh(),
        )

    def forward(self, x, edges):
        h = self.enc_in(torch.cat([x, edges], dim=1))
        h = self.down(h)
        h = self.res_blocks(h)
        h = self.up(h)
        return self.dec_out(torch.cat([h, edges], dim=1))


class PatchDiscriminator(nn.Module):
    def __init__(self, input_nc=3, ndf=64, n_layers=3):
        super().__init__()
        layers = [nn.Conv2d(input_nc, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        nf = ndf
        for i in range(1, n_layers):
            layers += [nn.Conv2d(nf, nf * 2, 4, 2, 1), nn.InstanceNorm2d(nf * 2), nn.LeakyReLU(0.2, True)]
            nf *= 2
        layers += [nn.Conv2d(nf, nf * 2, 4, 1, 1), nn.InstanceNorm2d(nf * 2), nn.LeakyReLU(0.2, True)]
        layers += [nn.Conv2d(nf * 2, 1, 4, 1, 1)]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


def load_generators(checkpoint_path, device="cpu"):
    """Loads whichever of G_A / G_B are present in this checkpoint.
    Returns (netG_A_or_None, netG_B_or_None) — callers unpack the one they need."""
    ck = torch.load(checkpoint_path, map_location=device)
    if not isinstance(ck, dict):
        raise TypeError(f"Expected a dict checkpoint at {checkpoint_path}, got {type(ck)}")

    netG_A = netG_B = None
    if "G_A" in ck:
        netG_A = EPIResnetGenerator().to(device)
        netG_A.load_state_dict(ck["G_A"])
        netG_A.eval()
    if "G_B" in ck:
        netG_B = EPIResnetGenerator().to(device)
        netG_B.load_state_dict(ck["G_B"])
        netG_B.eval()

    if netG_A is None and netG_B is None:
        raise KeyError(f"Checkpoint at {checkpoint_path} has neither 'G_A' nor 'G_B'. Found: {list(ck.keys())}")
    return netG_A, netG_B