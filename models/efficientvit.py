import torch
import torch.nn as nn
import math


# Efficient attention (lightweight) - a compact attention block that uses depthwise conv for tokens
class EfficientAttention(nn.Module):
    def __init__(self, dim, num_heads=4, qkv_bias=True, attn_ratio=2):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        hidden_dim = int(dim * attn_ratio)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        # lightweight projection with depthwise conv over reshaped tokens (spatial mixing)
        self.dw = nn.Conv2d(num_heads, num_heads, kernel_size=3,
                            padding=1, groups=num_heads, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, H, W):
        # x: (B, N, C) where N = H*W
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C //
                                  self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each: (B, heads, N, head_dim)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = attn @ v  # (B, heads, N, head_dim)
        out = out.transpose(1, 2).reshape(B, N, C)
        # spatial DW conv mixing: reshape heads into spatial map to apply depthwise conv
        # prepare (B, heads, H, W, head_dim) -> merge head_dim into channels per-head via projection
        # simplified: reshape to (B, heads, H, W) by aggregating head_dim (mean) then DW conv then broadcast back
        out_map = out.view(B, H, W, C).permute(0, 3, 1, 2)  # (B, C, H, W)
        # reduce channels to num_heads to apply DW conv cheaply
        pooled = out_map.mean(dim=1, keepdim=True)  # (B,1,H,W)
        # tile to heads
        heads_map = pooled.repeat(1, self.num_heads, 1, 1)
        heads_map = self.dw(heads_map)  # (B, heads, H, W)
        # project back to token space
        heads_map = heads_map.mean(dim=1, keepdim=True)  # (B,1,H,W)
        heads_map = heads_map.repeat(1, C, 1, 1)
        out_map = out_map + heads_map
        out = out_map.permute(0, 2, 3, 1).reshape(B, N, C)
        return self.proj(out)


class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim=None):
        super().__init__()
        out_dim = out_dim or in_dim
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class EfficientBlock(nn.Module):
    def __init__(self, dim, num_heads=4, mlp_ratio=3.0, drop=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = EfficientAttention(dim, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(dim, hidden_dim)

        def forward(self, x, H, W):
            x = x + self.attn(self.norm1(x), H, W)
            x = x + self.mlp(self.norm2(x))
            return x


class ConvStem(nn.Module):
    def __init__(self, in_ch=3, out_ch=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch//2, kernel_size=3,
                      stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch//2),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch//2, out_ch, kernel_size=3,
                      stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class EfficientViT(nn.Module):

    def __init__(self, img_size=64, in_chans=3, num_classes=10, embed_dim=128, depth=6, num_heads=4):
        super().__init__()
        self.stem = ConvStem(in_ch=in_chans, out_ch=embed_dim)
        self.img_size = img_size
        self.patch_dim = embed_dim
        # flatten tokens
        # compute H,W after stem: two stride-2 convs -> img_size/4
        self.H = self.W = img_size // 4
        N = self.H * self.W
        self.pos = nn.Parameter(torch.zeros(1, N, embed_dim))
        self.blocks = nn.ModuleList(
            [EfficientBlock(embed_dim, num_heads=num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
            if getattr(m, 'bias', None) is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        B = x.shape[0]
        x = self.stem(x)  # (B, C, H, W)
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1).reshape(B, H*W, C)
        x = x + self.pos

        for blk in self.blocks:
            x = blk(x, H, W)
        x = self.norm(x)
        x = x.mean(dim=1)
        return self.head(x)


if __name__ == '__main__':
    m = EfficientViT(img_size=64, num_classes=10)
    x = torch.randn(4, 3, 64, 64)
    print(m(x).shape)
