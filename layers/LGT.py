import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    """Splits the input image into patches and embeds them."""

    def __init__(self, in_channels: int = 4, embed_dim: int = 192, patch_size: int = 4):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (N, C, W, H) -> (N, embed_dim, W/p, H/p) -> (N, L, embed_dim)
        x = self.proj(x).flatten(2).transpose(1, 2)
        return self.norm(x)


class WindowAttention(nn.Module):
    """Multi-head self-attention restricted to non-overlapping windows (local)."""

    def __init__(self, dim: int, num_heads: int = 4, window_size: int = 7, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.window_size = window_size

        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        # Relative position bias
        self.rel_pos = nn.Parameter(torch.zeros(window_size * window_size, window_size * window_size))
        nn.init.trunc_normal_(self.rel_pos, std=0.02)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        N, L, C = x.shape
        # Pad H, W to multiples of window_size
        pad_h = (self.window_size - H % self.window_size) % self.window_size
        pad_w = (self.window_size - W % self.window_size) % self.window_size
        Hp, Wp = H + pad_h, W + pad_w

        x = x.view(N, H, W, C).permute(0, 3, 1, 2)
        if pad_h or pad_w:
            x = nn.functional.pad(x, (0, pad_w, 0, pad_h))
        x = x.permute(0, 2, 3, 1).reshape(N, Hp // self.window_size, self.window_size,
                                          Wp // self.window_size, self.window_size, C)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(-1, self.window_size * self.window_size, C)

        Bn, Lw, _ = x.shape
        qkv = self.qkv(x).reshape(Bn, Lw, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # q = nn.functional.normalize(q, dim=-1)  # before scaling
        # k = nn.functional.normalize(k, dim=-1)
        # v = nn.functional.normalize(v, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.scale + self.rel_pos[:Lw, :Lw]
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(Bn, Lw, C)
        x = self.proj_drop(self.proj(x))

        # Undo windowing and padding
        x = x.reshape(N, Hp // self.window_size, Wp // self.window_size,
                      self.window_size, self.window_size, C)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(N, Hp, Wp, C)
        x = x[:, :H, :W, :].reshape(N, L, C)
        return x


class GlobalAttention(nn.Module):
    """Cross-attention from global tokens to all patches (global context)."""

    def __init__(self, dim: int, num_heads: int = 4, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, tokens: torch.Tensor, patches: torch.Tensor) -> torch.Tensor:
        N, M, C = tokens.shape
        _, L, _ = patches.shape
        q = self.q(tokens).reshape(N, M, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv(patches).reshape(N, L, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(N, M, C)
        return self.proj_drop(self.proj(out))


class TransformerBlock(nn.Module):
    """Pre-norm block with residual connections."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, dim), nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return x


class LocalGlobalTransformerLayer(nn.Module):
    """
    One Local-Global layer:
      1. Local branch: windowed self-attention over patches.
      2. Global branch: M learnable tokens cross-attend to all patches.
      3. Broadcast global tokens back to patches (cross-attention patches -> tokens).
    """

    def __init__(self, dim: int, num_heads: int = 4, num_global_tokens: int = 16,
                 window_size: int = 7, mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        # Local branch
        self.local_norm = nn.LayerNorm(dim)
        self.local_attn = WindowAttention(dim, num_heads, window_size, drop, drop)
        self.local_mlp = TransformerBlock(dim, num_heads, mlp_ratio, drop)  # reuse as FFN block

        # Global branch
        self.global_tokens = nn.Parameter(torch.zeros(1, num_global_tokens, dim))
        nn.init.trunc_normal_(self.global_tokens, std=0.02)
        self.global_norm1 = nn.LayerNorm(dim)
        self.global_attn = GlobalAttention(dim, num_heads, drop, drop)
        self.global_block = TransformerBlock(dim, num_heads, mlp_ratio, drop)

        # Broadcast: patches read from global tokens
        self.broadcast_norm_p = nn.LayerNorm(dim)
        self.broadcast_norm_t = nn.LayerNorm(dim)
        self.broadcast_attn = GlobalAttention(dim, num_heads, drop, drop)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        N, L, C = x.shape

        # --- Local branch ---
        x = x + self.local_attn(self.local_norm(x), H, W)

        # --- Global branch ---
        tokens = self.global_tokens.expand(N, -1, -1)
        tokens = tokens + self.global_attn(self.global_norm1(tokens), x)
        tokens = self.global_block(tokens)

        # --- Broadcast global context back to patches ---
        x = x + self.broadcast_attn(self.broadcast_norm_p(x), self.broadcast_norm_t(tokens))

        return x


class VisionLocalGlobalTransformer(nn.Module):
    """
    Vision Local-Global Transformer.

    Input:  (N, C, W, H) with C typically 4.
    Output: dict with
      - 'feature_map': (N, embed_dim, W/p, H/p) spatial feature map, ready for
        any downstream head (regression, classification, segmentation...).
      - 'pooled': (N, embed_dim) globally pooled + global-token-concatenated
        summary vector.

    Args:
        in_channels: number of input channels (4 here).
        embed_dim: base embedding dimension.
        depths: number of Local-Global layers per stage.
        num_heads: attention heads per stage.
        patch_size: patchify stride.
        window_size: local attention window size (in patches).
        num_global_tokens: learnable global tokens per stage.
    """

    def __init__(
        self,
        in_channels: int = 4,
        embed_dims=(96, 192, 384),
        depths=(2, 2, 6),
        num_heads=(3, 6, 12),
        patch_size: int = 4,
        window_size: int = 7,
        num_global_tokens: int = 16,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
    ):
        super().__init__()
        self.patch_embed = PatchEmbed(in_channels, embed_dims[0], patch_size)
        self.window_size = window_size
        self.num_global_tokens = num_global_tokens

        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        dims = list(embed_dims)

        for i, depth in enumerate(depths):
            if i > 0:
                # Patch merging: 2x2 spatial downsample, channel concat -> linear
                self.downsamples.append(nn.Sequential(
                    nn.Conv2d(dims[i - 1], dims[i], kernel_size=2, stride=2),
                ))
            self.stages.append(nn.ModuleList([
                LocalGlobalTransformerLayer(
                    dim=dims[i], num_heads=num_heads[i],
                    num_global_tokens=num_global_tokens,
                    window_size=window_size, mlp_ratio=mlp_ratio, drop=drop_rate,
                ) for _ in range(depth)
            ]))

        self.norm = nn.LayerNorm(dims[-1])

    def forward(self, x: torch.Tensor) -> dict:
        N, C, W, H = x.shape
        x = self.patch_embed(x)  # (N, L0, D0)
        Hp, Wp = W // self.patch_embed.proj.stride[0], H // self.patch_embed.proj.stride[1]

        for i, (down, layers) in enumerate(zip([None] + list(self.downsamples), self.stages)):
            if down is not None:
                x = x.transpose(1, 2).reshape(N, -1, Hp, Wp)
                x = down(x)  # (N, D_i, Hp/2, Wp/2)
                Hp, Wp = Hp // 2, Wp // 2
                x = x.flatten(2).transpose(1, 2)

            for layer in layers:
                x = layer(x, Hp, Wp)

        x = self.norm(x)  # (N, L, D)
        self.feature_map = x.transpose(1, 2).reshape(N, -1, Hp, Wp)  # (N, D, Hp, Wp)

        self.pooled = self.feature_map.mean(dim=(2, 3))  # (N, D)

        return {"feature_map": self.feature_map, "pooled": self.pooled}
        # return feature_map

# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    model = VisionLocalGlobalTransformer(in_channels=4)
    img = torch.randn(8, 4, 224, 224)  # batch of 8, 4 channels, 224x224
    out = model(img)
    print(out["feature_map"].shape)  # torch.Size([8, 384, 7, 7])
    print(out["pooled"].shape)       # torch.Size([8, 384])

    # Plug into a head, e.g.:
    # head = nn.Linear(384, 1)              # regression
    # head = nn.Linear(384, num_classes)    # classification
    # head(out["pooled"])