import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os


from torch.utils.data import Dataset, DataLoader, random_split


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
        # Convert label string to tensor of indices
        label_tensor = torch.tensor([ord(c) - ord('a') for c in label], dtype=torch.long)
        
        if self.transform:
            image = self.transform(image)

        return image, label_tensor

# OCR Model definition remains the same
class OCRModel(nn.Module):
    def __init__(self, cnn_out_channels=256, rnn_hidden_dim=128, output_dim=26, num_rnn_layers=2, dropout=0.3):
        super(OCRModel, self).__init__()
        
        # CNN layers
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, cnn_out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(cnn_out_channels),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        # RNN layers
        self.rnn = nn.LSTM(cnn_out_channels, rnn_hidden_dim, num_rnn_layers, dropout=dropout, batch_first=True)
        self.fc = nn.Linear(rnn_hidden_dim, output_dim)
        
    def forward(self, x):
        # CNN forward pass
        features = self.cnn(x)
        
        # Reshape for RNN
        batch_size, channels, height, width = features.size()
        features = features.permute(0, 2, 3, 1).reshape(batch_size, -1, channels)
        
        # RNN forward pass
        rnn_out, _ = self.rnn(features)
        
        # Fully connected layer
        outputs = self.fc(rnn_out)
        
        return outputs

# Modified training loop with proper error handling
def train(model, dataloader, criterion, optimizer, num_epochs=10):
    model.train()
    device = next(model.parameters()).device  # Get the device from the model
    
    for epoch in range(num_epochs):
        total_loss = 0
        for batch_idx, (images, labels) in enumerate(dataloader):
            try:
                # Move data to device
                images = images.to(device)
                labels = labels.to(device)  # Now labels are already tensors from the dataset
                
                # Forward pass
                outputs = model(images)
                
                # Reshape outputs and labels for loss calculation
                # outputs shape: (batch_size, sequence_length, output_dim)
                batch_size, seq_len, _ = outputs.size()
                outputs = outputs.reshape(-1, output_dim)  # (batch_size * sequence_length, output_dim)
                labels = labels.reshape(-1)  # (batch_size * sequence_length)
                
                # Compute loss
                loss = criterion(outputs, labels)
                
                # Backward pass and optimization
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                
                if (batch_idx + 1) % 10 == 0:  # Print every 10 batches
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
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(ocr_model.parameters(), lr=0.001)

# Data transforms
transform = transforms.Compose([
    transforms.Resize((256, 64)),
    transforms.ToTensor()
])

# Create dataset and dataloader
dataset = OCRDataset(image_dir=r'data\external\DataSetForA5_4_2', transform=transform)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)


train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

# Create DataLoader for train and validation sets
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# Train the model
train(ocr_model, train_loader, criterion, optimizer)