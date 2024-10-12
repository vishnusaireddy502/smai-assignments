
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../..')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import models.MLP.mlp as mlp
import wandb

def describe_data(data):
    # print(data.info())
    # print(data.describe())
    mean = data.mean()
    median = data.median()
    mode = data.mode()
    std = data.std()

    print(f'Mean: {mean}')
    print(f'Median: {median}')
    print(f'Mode: {mode}')
    print(f'Standard Deviation: {std}')

    # Plot the data
    # print(data.columns)

    #plot histogram

    data.hist(bins=50, figsize=(20,15))
    plt.show()

def NormalizeAndStandardize(data):
    #fill missing values with mean  
    data = data.fillna(data.mean())

    # Normalize data
    data = (data - data.min()) / (data.max() - data.min())

    # Standardize data
    data = (data - data.mean()) / data.std()

    
    

    return data

def data_partitions(data):
    # Split data into training and testing
    train = data.sample(frac=0.8, random_state=200)
    test = data.drop(train.index)


    return train, test

# Load Housing Data
data = pd.read_csv(r'data\external\HousingData.csv')
# describe_data(data)
# Normalize and Standardize data
data = NormalizeAndStandardize(data)
# Split data into training and testing
# print(data.isnull().sum())
train, test = data_partitions(data)



def test_mlp_for_regression(train, test):
    # Create MLP model

   

    model = mlp.MLP(lr=1e-5, activation = 'sigmoid', optimizer= 'mini-batch', hidden_layers=2, neurons_per_layer=[10, 20], batch_size=32, epochs = 100, classification=False)
    X_train = train.drop('MEDV', axis=1)
    y_train = train['MEDV']

    X_train = X_train.to_numpy()
    y_train = y_train.to_numpy()
    y_train = y_train.reshape(-1, 1)

    X_test = test.drop('MEDV', axis=1)
    y_test = test['MEDV']

    X_test = X_test.to_numpy()
    y_test = y_test.to_numpy()
    y_test = y_test.reshape(-1, 1)

    # print('Shape of X_train', X_train.shape)
    # print('shape of y_train',y_train.shape)

    model.fit(X_train, y_train)

# Model Training & Hyperparameter Tuning using W&B
# (15 marks)
# • Log your scores - loss (Mean Squared Error) on the validation set using
# W&B.
# • Report metrics: MSE, RMSE, R-squared.
# Tune your model on various hyperparameters, such as learning rate, activation
# functions, optimizers, and hidden layer neurons.
# 1. Plot the trend of loss values (MSE) with change in these hyperparameters
# using W&B. (5)
# 2. Generate a table listing all the hyperparameters tested and their corresponding
# metrics mentioned above. (5)
# 3. Report the parameters for the best model that you get (for the various
# values you trained the model on). 

import wandb

import wandb
import wandb
import numpy as np

import wandb
import numpy as np
import numpy as np
import matplotlib.pyplot as plot
 # Assuming this is your custom MLP implementation

def plot_results(x_label, y_label, x_data, y_data, title):
    plt.figure(figsize=(10, 6))
    plt.plot(x_data, y_data, 'o-')
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True)
    plt.show()
import wandb
import numpy as np
import wandb
import matplotlib.pyplot as plt
import numpy as np
import wandb
import matplotlib.pyplot as plt
import numpy as np
import numpy as np
import matplotlib.pyplot as plt
import wandb
# Assuming you have a custom MLP class defined in a module called mlp
# from mlp import MLP  # Uncomment this line to import your MLP class
import numpy as np
import matplotlib.pyplot as plt
import wandb
# Assuming you have a custom MLP class defined in a module called mlp
# from mlp import MLP  # Uncomment this line to import your MLP class

def tune_mlp_for_regression(train, test):
    X_train = train.drop('MEDV', axis=1).to_numpy()
    y_train = train['MEDV'].to_numpy().reshape(-1, 1)
    X_test = test.drop('MEDV', axis=1).to_numpy()
    y_test = test['MEDV'].to_numpy().reshape(-1, 1)

    # Hyperparameters to tune
    lr = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    activation = ['sigmoid', 'relu', 'tanh']
    optimizer = ['mini-batch', 'sgd', 'batch']
    neurons_per_layer = [[10], [10, 20], [10, 20, 30]]  # This implicitly defines the number of hidden layers

    # Initialize variables to store best hyperparameters
    best_mse = float('inf')
    best_hyperparams = {}

    # Fixed values for other hyperparameters
    fixed_activation = 'relu'
    fixed_optimizer = 'sgd'
    fixed_neurons_per_layer = [10, 20]

    def create_bar_chart(title, x_labels, mse, rmse, r_squared):
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(x_labels))
        width = 0.25

        ax.bar(x - width, mse, width, label='MSE')
        ax.bar(x, rmse, width, label='RMSE')
        ax.bar(x + width, r_squared, width, label='R-squared')

        ax.set_ylabel('Scores')
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels)
        ax.legend()

        plt.tight_layout()
        return fig

    # Tuning learning rate
    lr_mse, lr_rmse, lr_r_squared = [], [], []
    for current_lr in lr:
        model = mlp.MLP(lr=current_lr, activation=fixed_activation, optimizer=fixed_optimizer,
                        neurons_per_layer=fixed_neurons_per_layer,
                        batch_size=32, epochs=100, classification=False)
        model.fit(X_train, y_train)
        current_mse = model.cost_fn(X_test, y_test)
        current_rmse = model.RMSE(X_test, y_test)
        current_r_squared = model.R_squared(X_test, y_test)

        lr_mse.append(current_mse)
        lr_rmse.append(current_rmse)
        lr_r_squared.append(current_r_squared)

        if current_mse < best_mse:
            best_mse = current_mse
            best_hyperparams = {'learning_rate': current_lr, 'activation': fixed_activation, 
                                'optimizer': fixed_optimizer, 'neurons_per_layer': fixed_neurons_per_layer}

    lr_chart = create_bar_chart('Learning Rate Tuning', lr, lr_mse, lr_rmse, lr_r_squared)

    # Tuning activation function
    act_mse, act_rmse, act_r_squared = [], [], []
    for current_activation in activation:
        model = mlp.MLP(lr=1e-3, activation=current_activation, optimizer=fixed_optimizer,
                        neurons_per_layer=fixed_neurons_per_layer,
                        batch_size=32, epochs=100, classification=False)
        model.fit(X_train, y_train)
        current_mse = model.cost_fn(X_test, y_test)
        current_rmse = model.RMSE(X_test, y_test)
        current_r_squared = model.R_squared(X_test, y_test)

        act_mse.append(current_mse)
        act_rmse.append(current_rmse)
        act_r_squared.append(current_r_squared)

        if current_mse < best_mse:
            best_mse = current_mse
            best_hyperparams = {'learning_rate': 1e-3, 'activation': current_activation, 
                                'optimizer': fixed_optimizer, 'neurons_per_layer': fixed_neurons_per_layer}

    act_chart = create_bar_chart('Activation Function Tuning', activation, act_mse, act_rmse, act_r_squared)

    # Tuning optimizer
    opt_mse, opt_rmse, opt_r_squared = [], [], []
    for current_optimizer in optimizer:
        model = mlp.MLP(lr=1e-3, activation=fixed_activation, optimizer=current_optimizer,
                        neurons_per_layer=fixed_neurons_per_layer,
                        batch_size=32, epochs=100, classification=False)
        model.fit(X_train, y_train)
        current_mse = model.cost_fn(X_test, y_test)
        current_rmse = model.RMSE(X_test, y_test)
        current_r_squared = model.R_squared(X_test, y_test)

        opt_mse.append(current_mse)
        opt_rmse.append(current_rmse)
        opt_r_squared.append(current_r_squared)

        if current_mse < best_mse:
            best_mse = current_mse
            best_hyperparams = {'learning_rate': 1e-3, 'activation': fixed_activation, 
                                'optimizer': current_optimizer, 'neurons_per_layer': fixed_neurons_per_layer}

    opt_chart = create_bar_chart('Optimizer Tuning', optimizer, opt_mse, opt_rmse, opt_r_squared)

    # Tuning network architecture
    arch_mse, arch_rmse, arch_r_squared = [], [], []
    for current_neurons_per_layer in neurons_per_layer:
        model = mlp.MLP(lr=1e-3, activation=fixed_activation, optimizer=fixed_optimizer,
                        neurons_per_layer=current_neurons_per_layer, hidden_layers=len(current_neurons_per_layer),
                        batch_size=32, epochs=100, classification=False)
        model.fit(X_train, y_train)
        current_mse = model.cost_fn(X_test, y_test)
        current_rmse = model.RMSE(X_test, y_test)
        current_r_squared = model.R_squared(X_test, y_test)

        arch_mse.append(current_mse)
        arch_rmse.append(current_rmse)
        arch_r_squared.append(current_r_squared)

        if current_mse < best_mse:
            best_mse = current_mse
            best_hyperparams = {'learning_rate': 1e-3, 'activation': fixed_activation, 
                                'optimizer': fixed_optimizer, 'neurons_per_layer': current_neurons_per_layer}

    arch_labels = [f"{len(npl)} layers: {npl}" for npl in neurons_per_layer]
    arch_chart = create_bar_chart('Network Architecture Tuning', arch_labels, arch_mse, arch_rmse, arch_r_squared)

    # Print best hyperparameters based on MSE
    print(f"Best Hyperparameters based on MSE: {best_hyperparams}")
    print(f"Best MSE: {best_mse}")

    # Log all charts to wandb
    wandb.init(project='housing-regression', name='hyperparameter_tuning_results')
    wandb.log({
        "Best Hyperparameters": best_hyperparams,
        "Best MSE": best_mse,
        "Learning Rate Tuning": wandb.Image(lr_chart),
        "Activation Function Tuning": wandb.Image(act_chart),
        "Optimizer Tuning": wandb.Image(opt_chart),
        "Network Architecture Tuning": wandb.Image(arch_chart)
    })
    wandb.finish()

# To assess the performance of the best model identified through hyperparameter
# tuning, evaluate it on the test set and report the metrics as
# outlined in section 3.3. (MSE, MAE).

def acessess_best_model(train, test):
    X_train = train.drop('MEDV', axis=1).to_numpy()
    y_train = train['MEDV'].to_numpy().reshape(-1, 1)
    X_test = test.drop('MEDV', axis=1).to_numpy()
    y_test = test['MEDV'].to_numpy().reshape(-1, 1)
    #  {'learning_rate': 0.001, 'activation': 'tanh', 'optimizer': 'sgd', 'neurons_per_layer': [10, 20]}

    best_hyperparams = {'learning_rate': 1e-3, 'activation': 'tanh', 'optimizer': 'sgd', 'neurons_per_layer': [10, 20]}

    model = mlp.MLP(lr=best_hyperparams['learning_rate'], activation=best_hyperparams['activation'], 
                    optimizer=best_hyperparams['optimizer'], neurons_per_layer=best_hyperparams['neurons_per_layer'],
                    batch_size=32, epochs=100, classification=False)
    model.fit(X_train, y_train)

    mse = model.cost_fn(X_test, y_test)
    

    print(f"MSE: {mse}")

    return mse


# In this part, we will perform binary classification on the Pima Indians Diabetes
# dataset (diabetes.csv), using MSE and BCE loss function in the final layer and
# observe their effects.
# 1. Use the MLP class to model a simple logistic regression model which takes
# input as the features of the data and maps it to one neuron followed by a
# sigmoid activation function. Make 2 models, one that uses BCE loss and
# the other that uses MSE loss. (5)
# 2. Plot the loss vs epochs for both models in two different plots. (5)
# 3. Note down the observations and differences that you see in both loss functions.
# What do you see in the convergence plots? (5)

def test_mlp_for_classification(train, test):
    # Create MLP model
    model_bce = mlp.MLP(lr=1e-3, activation='sigmoid', optimizer='mini-batch', hidden_layers=1, neurons_per_layer=[1], batch_size=32, epochs=100, classification=True)
    model_mse = mlp.MLP(lr=1e-3, activation='sigmoid', optimizer='mini-batch', hidden_layers=1, neurons_per_layer=[1], batch_size=32, epochs=100, classification=True)

    
    X_train = train.drop('MEDV', axis=1).to_numpy()
    y_train = train['MEDV'].to_numpy().reshape(-1, 1)
    X_test = test.drop('MEDV', axis=1).to_numpy()
    y_test = test['MEDV'].to_numpy().reshape(-1, 1)

    model_bce.fit(X_train, y_train)
    model_mse.fit(X_train, y_train)

    # Plot loss vs epochs
    plt.figure(figsize=(10, 6))
    plt.plot(model_bce.bce_loss(X_test, y_test), label='BCE Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('BCE Loss vs Epochs')
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(10, 6))
    
    print('bse:', model_mse.mse_loss(X_test, y_test))
    plt.plot(model_mse.mse_loss(X_test, y_test), label='MSE Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('MSE Loss vs Epochs')
    plt.legend()
    plt.grid(True)
    plt.show()


# acessess_best_model(train, test)


# test_mlp_for_regression(train, test)

diabates_data = pd.read_csv(r'data\external\diabetes.csv')
# describe_data(data)
# Normalize and Standardize data
data = NormalizeAndStandardize(data)
# Split data into training and testing
# print(data.isnull().sum())
# test_mlp_for_classification(train, test)
# tune_mlp_for_regression(train, test)

train, test = data_partitions(data)
test_mlp_for_classification(train, test)
# test_mlp_for_regression(train, test)
# tune_mlp_for_regression(train, test)
