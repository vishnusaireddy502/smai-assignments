import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import re
from PIL import Image
from torch.utils.data import Dataset, DataLoader
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../..')


def loader_for_no_digits(path_to_data = r'data/external/double_mnist', train  = True):

    labels = {'train':[], 'test':[], 'val':[]}
    images = {'train':[], 'test':[], 'val':[]}
    intital_path = path_to_data

    for train_val_test in ['train', 'val', 'test']:
        path_to_data = os.path.join(intital_path,train_val_test)

        for folder in os.listdir(path_to_data):
            folder_path = os.path.join(path_to_data, folder)
            if folder == '0':
                label = 0
            else:
                label = len(folder)

            for file in os.listdir(folder_path):
                file_path = os.path.join(folder_path, file)
                labels[train_val_test].append(label)
                images[train_val_test].append(np.array(Image.open(file_path).convert('L')))
    return labels, images




class MultiMNISTDataset(Dataset):
    
    def __init__(self, images, labels):

        self.images = images
        self.labels = labels


    def __len__(self):

        return len(self.images)


    def __getitem__(self, idx):

        image = self.images[idx]
        label = self.labels[idx]
        
        return image, label

# class CNN(torch.nn.Module):
#     def __init__(self, task = 'regression', activation = 'relu', no_of_cnn = 1, lr = 0.001, droup_out_rate):
#         super().__init__()
#         self.conv1 = torch.nn.Conv2d(1, 2, 5, 2)
#         # self.maxpool = torch.nn.MaxPool2d(2)
#         self.Linear = torch.nn.Linear(in_features= 59, 1)


#     def forward(self, X, Y):
#         return self.Linear(self.conv1(X))


import models.CNN.cnn as cnn


#Loadibng the data
labels, images = loader_for_no_digits()

# Organize the data into a DataLoader

#train
train_data_images = images['train']
train_data_labels = labels['train']
train_dataset = MultiMNISTDataset(train_data_images, train_data_labels)
train_data_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=False)

#Test
test_data_images = images['test']
test_data_labels = labels['test']
test_dataset = MultiMNISTDataset(test_data_images, test_data_labels)
test_data_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False)

#val
val_data_images = images['val']
val_data_labels = labels['val']
val_dataset = MultiMNISTDataset(val_data_images, val_data_labels)
val_data_loader = torch.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False)

# Create an iterator for the data
iterator_of_test_data = iter(test_data_loader)
iterator_of_train_data = iter(train_data_loader)
iterator_of_val_data = iter(val_data_loader)



