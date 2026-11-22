"""Küçük bir CNN (R5: Colab ücretsiz / CPU'da eğitilebilecek boyutta, ~390K parametre)."""
import torch
import torch.nn as nn

from . import config as C


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SoundCNN(nn.Module):
    def __init__(self, n_classes=len(C.CLASSES), width=16, dropout=0.3):
        super().__init__()
        w = width
        self.features = nn.Sequential(conv_block(1, w), conv_block(w, 2 * w),
                                      conv_block(2 * w, 4 * w), conv_block(4 * w, 8 * w))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(8 * w, n_classes))

    def forward(self, x):                 # x: (B, 1, n_mels, frames)
        h = self.features(x)
        h = h.mean(dim=(2, 3))            # global ortalama havuzlama
        return self.head(h)


if __name__ == "__main__":
    m = SoundCNN()
    print(sum(p.numel() for p in m.parameters()), "parametre")
    print(m(torch.zeros(2, 1, C.N_MELS, 101)).shape)
