import torch
import torch.nn as nn
import torch.nn.functional as F
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F

class CnnAutoencoder(nn.Module):
    def __init__(self, num_filters=(16, 32, 64), kernel_size=3):
        super(CnnAutoencoder, self).__init__()
        
        # Calculate padding to maintain size
        # For kernel_size=3: padding=1
        # For kernel_size=5: padding=2
        padding = kernel_size // 2
        
        # Encoder
        self.encode = nn.Sequential(
            # 28x28 -> 14x14
            nn.Conv2d(in_channels=1, out_channels=num_filters[0], 
                     kernel_size=kernel_size, stride=2, padding=padding),
            nn.ReLU(True),
            # 14x14 -> 7x7
            nn.Conv2d(in_channels=num_filters[0], out_channels=num_filters[1], 
                     kernel_size=kernel_size, stride=2, padding=padding),
            nn.ReLU(True),
            # 7x7 -> 4x4
            nn.Conv2d(in_channels=num_filters[1], out_channels=num_filters[2], 
                     kernel_size=kernel_size, stride=2, padding=padding),
            nn.ReLU(True),
        )
        
        # Decoder
        self.decode = nn.Sequential(
            # 4x4 -> 7x7
            nn.ConvTranspose2d(in_channels=num_filters[2], out_channels=num_filters[1], 
                             kernel_size=kernel_size, stride=2, padding=padding, 
                             output_padding=1),
            nn.ReLU(True),
            # 7x7 -> 14x14
            nn.ConvTranspose2d(in_channels=num_filters[1], out_channels=num_filters[0], 
                             kernel_size=kernel_size, stride=2, padding=padding,
                             output_padding=1),
            nn.ReLU(True),
            # 14x14 -> 28x28
            nn.ConvTranspose2d(in_channels=num_filters[0], out_channels=1, 
                             kernel_size=kernel_size, stride=2, padding=padding,
                             output_padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Add size check for debugging
        original_size = x.size()
        x = self.encode(x)
        x = self.decode(x)
        # Ensure output size matches input size
        if x.size() != original_size:
            x = F.interpolate(x, size=(original_size[2], original_size[3]), mode='bilinear', align_corners=False)
        return x

    def get_encoded_size(self, input_size=(28, 28)):
        """Calculate the size of encoded representation"""
        with torch.no_grad():
            sample = torch.zeros(1, 1, *input_size)
            encoded = self.encode(sample)
            return encoded.shape[1:]