import torch
from torch import nn

torch.manual_seed(42)
batch, channels, height, width = 2, 3, 224, 224
patch_size, embed_dim = 16, 768
image = torch.randn(batch, channels, height, width)
patch_embed = nn.Conv2d(
    channels, embed_dim, kernel_size=patch_size, stride=patch_size
)

feature_map = patch_embed(image)                 # [2, 768, 14, 14]
tokens = feature_map.flatten(2).transpose(1, 2)  # [2, 196, 768]
patch = image[:, :, 16:32, 48:64].reshape(batch, -1)
weight = patch_embed.weight.flatten(1)
reference = patch @ weight.T + patch_embed.bias
torch.testing.assert_close(tokens[:, 17], reference, rtol=1e-5, atol=1e-5)
print(tokens.shape)
