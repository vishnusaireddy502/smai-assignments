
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

def tune_mlp_for_regression(train, test):
    X_train = train.drop('MEDV', axis=1).to_numpy()
    y_train = train['MEDV'].to_numpy().reshape(-1, 1)
    X_test = test.drop('MEDV', axis=1).to_numpy()
    y_test = test['MEDV'].to_numpy().reshape(-1, 1)

    # Hyperparameters to tune
    lr = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    activation = ['sigmoid', 'relu', 'tanh']
    optimizer = ['mini-batch', 'sgd', 'batch']
    hidden_layers = [1, 2, 3]
    neurons_per_layer = [[10], [10, 20], [10, 20, 30]]

    # Fixed values for other hyperparameters
    fixed_activation = 'relu'
    fixed_optimizer = 'sgd'
    fixed_hidden_layers = 2
    fixed_neurons_per_layer = [10, 20]

    import wandb
import matplotlib.pyplot as plt
import numpy as np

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
        lr_mse.append(model.cost_fn(X_test, y_test))
        lr_rmse.append(model.RMSE(X_test, y_test))
        lr_r_squared.append(model.R_squared(X_test, y_test))

    lr_chart = create_bar_chart('Learning Rate Tuning', lr, lr_mse, lr_rmse, lr_r_squared)

    # Tuning activation function
    act_mse, act_rmse, act_r_squared = [], [], []
    for current_activation in activation:
        model = mlp.MLP(lr=1e-3, activation=current_activation, optimizer=fixed_optimizer,
                        neurons_per_layer=fixed_neurons_per_layer,
                        batch_size=32, epochs=100, classification=False)
        model.fit(X_train, y_train)
        act_mse.append(model.cost_fn(X_test, y_test))
        act_rmse.append(model.RMSE(X_test, y_test))
        act_r_squared.append(model.R_squared(X_test, y_test))

    act_chart = create_bar_chart('Activation Function Tuning', activation, act_mse, act_rmse, act_r_squared)

    # Tuning optimizer
    opt_mse, opt_rmse, opt_r_squared = [], [], []
    for current_optimizer in optimizer:
        model = mlp.MLP(lr=1e-3, activation=fixed_activation, optimizer=current_optimizer,
                        neurons_per_layer=fixed_neurons_per_layer,
                        batch_size=32, epochs=100, classification=False)
        model.fit(X_train, y_train)
        opt_mse.append(model.cost_fn(X_test, y_test))
        opt_rmse.append(model.RMSE(X_test, y_test))
        opt_r_squared.append(model.R_squared(X_test, y_test))

    opt_chart = create_bar_chart('Optimizer Tuning', optimizer, opt_mse, opt_rmse, opt_r_squared)

    # Tuning network architecture (combined hidden layers and neurons per layer)
    arch_mse, arch_rmse, arch_r_squared = [], [], []
    for current_neurons_per_layer in neurons_per_layer:
        model = mlp.MLP(lr=1e-3, activation=fixed_activation, optimizer=fixed_optimizer,
                        neurons_per_layer=current_neurons_per_layer,hidden_layers=len(current_neurons_per_layer),
                        batch_size=32, epochs=100, classification=False)
        model.fit(X_train, y_train)
        arch_mse.append(model.cost_fn(X_test, y_test))
        arch_rmse.append(model.RMSE(X_test, y_test))
        arch_r_squared.append(model.R_squared(X_test, y_test))

    arch_labels = [f"{len(npl)} layers: {npl}" for npl in neurons_per_layer]
    arch_chart = create_bar_chart('Network Architecture Tuning', arch_labels, arch_mse, arch_rmse, arch_r_squared)

    # Log all charts to wandb
    wandb.init(project='housing-regression', name='hyperparameter_tuning_results')
    wandb.log({
        "Learning Rate Tuning": wandb.Image(lr_chart),
        "Activation Function Tuning": wandb.Image(act_chart),
        "Optimizer Tuning": wandb.Image(opt_chart),
        "Network Architecture Tuning": wandb.Image(arch_chart)
    })
    wandb.finish()
tune_mlp_for_regression(train, test)


# test_mlp_for_regression(train, test)
