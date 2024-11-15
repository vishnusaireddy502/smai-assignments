import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
from torch.nn.utils.rnn import pad_sequence

# Define Dataset class
class OCRDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.image_paths = os.listdir(image_dir)
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = os.path.join(self.image_dir, self.image_paths[idx])
        image = Image.open(image_path).convert("RGB")
        
        # Get label from filename
        label = self.image_paths[idx].split('_')[1].split('.')[0]
        
        # Ensure that labels are within the valid range of 'a' to 'z'
        label_tensor = torch.tensor(
            [ord(c) - ord('a') for c in label if 'a' <= c <= 'z'], dtype=torch.long
        )
        
        if self.transform:
            image = self.transform(image)

        return image, label_tensor


# Custom collate function
def collate_fn(batch):
    # Separate images and labels
    images, labels = zip(*batch)
    
    # Stack images (they're all the same size due to transform)
    images = torch.stack(images, 0)
    
    # Get lengths of each label sequence for packing
    lengths = [len(label) for label in labels]
    max_len = max(lengths)
    
    # Pad sequences to max length
    padded_labels = pad_sequence(labels, batch_first=True, padding_value=-1)
    
    return images, padded_labels, torch.tensor(lengths)

# OCR Model with length handling
class OCRModel(nn.Module):
    def __init__(self, cnn_out_channels=256, rnn_hidden_dim=128, output_dim=26, num_rnn_layers=2, dropout=0.3):
        super(OCRModel, self).__init__()
        
        # CNN layers
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # Reduces height and width by 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),  # Reduces height and width by 2
            nn.Conv2d(128, cnn_out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(cnn_out_channels),
            nn.ReLU(),
            nn.MaxPool2d((2, 2))  # Final downsample to match desired timesteps
        )
        
        # RNN layers
        self.rnn = nn.LSTM(cnn_out_channels, rnn_hidden_dim, num_rnn_layers, dropout=dropout, batch_first=True)
        self.fc = nn.Linear(rnn_hidden_dim, output_dim)
        
    def forward(self, x):
        # CNN forward pass
        features = self.cnn(x)  # Features shape: [batch_size, channels, height, width]
        
        # Reshape for RNN input
        batch_size, channels, height, width = features.size()
        features = features.permute(0, 2, 3, 1).reshape(batch_size, -1, channels)
        # Features shape: [batch_size, timesteps, channels], where timesteps = height * width
        
        # RNN forward pass
        rnn_out, _ = self.rnn(features)  # RNN output shape: [batch_size, timesteps, rnn_hidden_dim]
        
        # Fully connected layer (output for each timestep)
        outputs = self.fc(rnn_out)  # Output shape: [batch_size, timesteps, output_dim]
        
        return outputs

def train(model, dataloader, criterion, optimizer, num_epochs=10):
    model.train()
    device = next(model.parameters()).device
    
    for epoch in range(num_epochs):
        total_loss = 0
        for batch_idx, (images, labels, lengths) in enumerate(dataloader):
            try:
                # Move data to device
                images = images.to(device)
                labels = labels.to(device)
                lengths = lengths.to(device)
                
                # Forward pass
                outputs = model(images)  # Outputs shape: [batch_size, timesteps, output_dim]
                
                outputs = outputs.to(device)
                # Create mask for valid positions based on lengths
                max_len = labels.size(1)
                mask = torch.arange(max_len).expand(len(lengths), max_len).to(device) < lengths.unsqueeze(1)


                # mask = mask.to(device)
                
                # Reshape outputs and labels, but only consider valid positions
                outputs = outputs[:, :max_len, :]  # Match the outputs with the max sequence length
                outputs = outputs[mask]  # Apply mask to outputs
                labels = labels[mask]    # Apply mask to labels
                
                # labels = labels.to(device)
                # Compute loss
                loss = criterion(outputs, labels)
                
                # Backward pass and optimization
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                
                if (batch_idx + 1) % 10 == 0:
                    print(f'Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx+1}/{len(dataloader)}], '
                          f'Loss: {loss.item():.4f}')
                    
            except Exception as e:
                print(f"Error in batch {batch_idx}: {str(e)}")
                continue
                
        avg_loss = total_loss / len(dataloader)
        print(f'Epoch [{epoch+1}/{num_epochs}], Average Loss: {avg_loss:.4f}')

# Hyperparameters
cnn_out_channels = 256
rnn_hidden_dim = 128
output_dim = 26  # Number of characters (assuming lowercase a-z)
num_rnn_layers = 2
dropout = 0.3

# Initialize model and move to device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ocr_model = OCRModel(cnn_out_channels, rnn_hidden_dim, output_dim, num_rnn_layers, dropout)
ocr_model.to(device)

# Loss function and optimizer
criterion = nn.CrossEntropyLoss(ignore_index=-1)  # Ignore padding index (-1)
optimizer = optim.Adam(ocr_model.parameters(), lr=0.001)

# Data transforms
transform = transforms.Compose([
    transforms.Resize((256, 64)),
    transforms.ToTensor()
])

# Create dataset and dataloader with custom collate_fn
dataset = OCRDataset(image_dir=r'data\external\DataSetForA5_4_2', transform=transform)
dataloader = DataLoader(
    dataset, 
    batch_size=32, 
    shuffle=True,
    collate_fn=collate_fn  # Add the custom collate function
)

# Train the model
train(ocr_model, dataloader, criterion, optimizer)