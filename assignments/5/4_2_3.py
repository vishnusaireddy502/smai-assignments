import torch
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader, random_split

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

# Function to calculate Average Number of Correct Characters
def calculate_correct_characters(preds, targets, lengths):
    correct_characters = 0
    total_characters = 0
    
    # Iterate through each sample in the batch
    for i in range(len(preds)):
        pred_sequence = preds[i][:lengths[i]]  # Only consider valid length
        target_sequence = targets[i][:lengths[i]]
        
        # Compare predictions to targets
        correct_characters += (pred_sequence == target_sequence).sum().item()
        total_characters += lengths[i].item()
    
    return correct_characters, total_characters

# Function to generate random baseline predictions
def random_baseline(lengths, vocab_size, device):
    baseline_preds = []
    for length in lengths:
        random_seq = torch.randint(0, vocab_size, (length,), device=device)
        baseline_preds.append(random_seq)
    return baseline_preds

# Modified training and validation loop
def train_and_evaluate(model, train_loader, val_loader, criterion, optimizer, output_dim, num_epochs=10):
    device = next(model.parameters()).device
    
    for epoch in range(num_epochs):
        # Training phase
        print(f"Epoch [{epoch+1}/{num_epochs}]")
        model.train()
        total_loss = 0
        
        for batch_idx, (images, labels, lengths) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            lengths = lengths.to(device)
            
            # Forward pass
            outputs = model(images)
            
            # Create mask and flatten outputs and labels
            max_len = labels.size(1)
            mask = torch.arange(max_len).expand(len(lengths), max_len).to(device) < lengths.unsqueeze(1)
            outputs = outputs[:, :max_len, :]  # Trim outputs to match labels
            outputs = outputs[mask]
            labels = labels[mask]
            
            # Compute loss
            loss = criterion(outputs, labels)
            
            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_train_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}], Training Loss: {avg_train_loss:.4f}")
        
        # Validation phase
        model.eval()
        total_correct_characters = 0
        total_characters = 0
        
        with torch.no_grad():
            for batch_idx, (images, labels, lengths) in enumerate(val_loader):
                images = images.to(device)
                labels = labels.to(device)
                lengths = lengths.to(device)
                
                # Forward pass
                outputs = model(images)
                
                # Get predictions by taking the argmax of the logits
                preds = torch.argmax(outputs, dim=-1)
                
                # Calculate correct characters
                correct_chars, total_chars = calculate_correct_characters(preds, labels, lengths)
                total_correct_characters += correct_chars
                total_characters += total_chars
        
        # Calculate Average Number of Correct Characters (across all samples)
        avg_correct_characters = total_correct_characters / total_characters
        print(f"Epoch [{epoch+1}/{num_epochs}], Validation Avg Correct Characters: {avg_correct_characters:.4f}")
        
        # Random baseline for comparison
        baseline_preds = random_baseline(lengths, output_dim, device)
        random_correct_characters = sum([(baseline_preds[i] == labels[i][:lengths[i]]).sum().item() for i in range(len(baseline_preds))])
        random_baseline_accuracy = random_correct_characters / total_characters
        print(f"Epoch [{epoch+1}/{num_epochs}], Random Baseline Correct Characters: {random_baseline_accuracy:.4f}")

# Example usage
# Assuming the model, criterion, optimizer, and dataloaders are defined:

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
dataloader = DataLoader(
    dataset, 
    batch_size=32, 
    shuffle=True,
    collate_fn=collate_fn  # Add the custom collate function
)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

# Create DataLoader for train and validation sets
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)

# Train the model

train_and_evaluate(ocr_model, train_loader, val_loader, criterion, optimizer, output_dim=26, num_epochs=10)
