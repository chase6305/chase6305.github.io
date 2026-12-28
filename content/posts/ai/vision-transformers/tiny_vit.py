import torch
from torch import nn


class TinyViT(nn.Module):
    def __init__(self, image_size=224, patch_size=16, num_classes=10):
        super().__init__()
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
               for v in (image_size, patch_size, num_classes)):
            raise ValueError("sizes and class count must be positive integers")
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")

        embed_dim, num_heads, depth = 192, 3, 4
        num_patches = (image_size // patch_size) ** 2
        self.image_size = image_size
        self.patch_embed = nn.Conv2d(
            3, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        block = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=4 * embed_dim,
            activation="gelu",
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(block, num_layers=depth)
        # TransformerEncoder clones the provided layer; give each clone fresh linear weights.
        for layer in self.encoder.layers:
            for module in layer.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
            nn.init.xavier_uniform_(layer.self_attn.in_proj_weight)
            if layer.self_attn.in_proj_bias is not None:
                nn.init.zeros_(layer.self_attn.in_proj_bias)

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("expected [batch, 3, height, width]")
        if image.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError("input resolution does not match configured image_size")
        tokens = self.patch_embed(image).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(image.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos_embed
        encoded = self.encoder(tokens)
        return self.head(self.norm(encoded[:, 0]))


if __name__ == "__main__":
    torch.manual_seed(42)
    model = TinyViT().eval()
    with torch.inference_mode():
        logits = model(torch.randn(2, 3, 224, 224))
    if logits.shape != (2, 10) or not torch.isfinite(logits).all():
        raise RuntimeError("unexpected classifier output")
    print(logits.shape)  # [2, 10]
