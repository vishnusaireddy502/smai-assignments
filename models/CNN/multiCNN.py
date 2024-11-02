import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiLabelCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(MultiLabelCNN, self).__init__()
        
        # Define convolutional layers
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        
        # Define pooling layer
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Define dropout layer
        self.dropout = nn.Dropout(p=0.5)
        
        # Define fully connected layers with updated input size for 128x128 images
        self.fc1 = nn.Linear(64 * 32 * 32, 128)
        self.fc2 = nn.Linear(128, num_classes)  # num_classes should match the number of labels
        
    def forward(self, x):
        # Pass input through first conv layer, activation, and pooling
        x = self.pool(F.relu(self.conv1(x)))
        
        # Pass through second conv layer, activation, and pooling
        x = self.pool(F.relu(self.conv2(x)))
        
        # Flatten the tensor
        x = x.view(-1, 64 * 32 * 32)
        
        # Pass through fully connected layers, activation, and dropout
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        
        # Output layer with sigmoid activation for multi-label classification
        x = torch.sigmoid(self.fc2(x))
        
        return x

# Example usage