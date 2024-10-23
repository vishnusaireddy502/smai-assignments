import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import re
from PIL import Image


sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../..')

def loader_for_no_digits(path_to_data = r'data/external/double_mnist', train  = True):
    labels = []
    images = []
    if train == True:
        path_to_data = path_to_data + r'\train'

        for folder in os.listdir(path_to_data):
            folder_path = os.path.join(path_to_data, folder)
            if folder == '0':
                label = 0
            else:
                label = len(folder)

            for file in os.listdir(folder_path):
                file_path = os.path.join(folder_path, file)
                labels.append(label)
                images.append(np.array(Image.open(file_path).convert('L')))
    return labels, images



    # for (root, directories, file_name) in os.walk(path_to_data):
    #     # print(root)
    #     # print(directories)
    #     if re.match("^[0-9]", os.path.basename(root)) :
    #         label =  len(os.path.basename(root))

    #         print(root)
    #         print('len:', len(os.path.basename(root)))
    #         print("------------------------------------------")
    #         print()

labels, images = loader_for_no_digits()

print(1 in images[0])
print(labels[0])
    