import torch
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights

class ViTSegmentation(nn.Module):
    def __init__(self, num_classes: int, image_size: int = 224):
        """
        Vision Transformer for semantic segmentation task
        Parameters
        ----------
        num_classes: int
            the number of classes
        image_size: int
            image size.
            input image shape must be (height, width) = (image_size, image_size)
        """
        super(ViTSegmentation, self).__init__()
        self.num_classes = num_classes

        # Pretrained Vision Transformer
        self.encoder = vit_b_16(weights=None)#weights=ViT_B_16_Weights.DEFAULT)
        self.encoder.heads = nn.Identity()  # Remove classification head

        # Get patch size
        self.patch_size = self.encoder.patch_size

        # Resize input images to multiples of 16
        new_size = (image_size // self.patch_size) * self.patch_size
        self.resize = nn.AdaptiveAvgPool2d((new_size, new_size))

        # Randomly initialize Positional Embedding.
        num_patches = (new_size // self.patch_size) ** 2
        self.encoder.encoder.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, 768))

        # Projection for decoder
        self.decoder_projection = nn.Conv2d(
            in_channels=768,  # ViT embedding size
            out_channels=256,
            kernel_size=1
        )

        # Decoder (simple upsampling)
        self.decoder = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, self.num_classes, kernel_size=1)
        )

        # Upsampling to match the original image size
        self.upsample = nn.Upsample(size=(image_size, image_size), mode="bilinear", align_corners=False)

    def forward(self, x):
        # Resize input
        x = self.resize(x)

        # Patch embedding
        patches = self.encoder.conv_proj(x)  # Convert input image to patches
        batch_size, num_channels, h, w = patches.shape
        patches = patches.flatten(2).transpose(1, 2)  # (B, P, C)

        # Add CLS token and pass through Transformer
        cls_tokens = self.encoder.class_token.expand(batch_size, -1, -1)  # (B, 1, 768)
        patches = torch.cat([cls_tokens, patches], dim=1)  # (B, P+1, 768)

        embeddings = self.encoder.encoder(patches)  # Transformer encoder

        # Extract patch embeddings and reshape to 2D feature map
        patch_embeddings = embeddings[:, 1:].transpose(1, 2).reshape(batch_size, 768, h, w)

        # Projection and decoding
        projected = self.decoder_projection(patch_embeddings)
        decoded = self.decoder(projected)

        # Upsample to original image size
        output = self.upsample(decoded)
        return output
