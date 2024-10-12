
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

    # Hyperparameters to tune one at a time
    lr = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    activation = ['sigmoid', 'relu', 'tanh']
    optimizer = ['mini-batch', 'sgd', 'batch']
    hidden_layers = [1, 2, 3]
    neurons_per_layer = [[10], [10, 20], [10, 20, 30]]

    # Fixed values for other hyperparameters while tuning each
    fixed_activation = 'relu'
    fixed_optimizer = 'sgd'
    fixed_hidden_layers = 2
    fixed_neurons_per_layer = [10, 20]

    # Tuning learning rate
    for current_lr in lr:
        # Initialize MLP model with current learning rate and fixed other parameters
        model = mlp.MLP(lr=current_lr, 
                        activation=fixed_activation, 
                        optimizer=fixed_optimizer, 
                        hidden_layers=fixed_hidden_layers, 
                        neurons_per_layer=fixed_neurons_per_layer, 
                        batch_size=32, epochs=100, classification=False)
        
        # Prepare data
        X_train = train.drop('MEDV', axis=1).to_numpy()
        y_train = train['MEDV'].to_numpy().reshape(-1, 1)
        X_test = test.drop('MEDV', axis=1).to_numpy()
        y_test = test['MEDV'].to_numpy().reshape(-1, 1)

        # Train the model
        model.fit(X_train, y_train)

        # Initialize wandb for logging
        wandb.init(project='housing-regression',
                   config={
                       "learning_rate": current_lr,
                       "activation": fixed_activation,
                       "optimizer": fixed_optimizer,
                       "hidden_layers": fixed_hidden_layers,
                       "neurons_per_layer": fixed_neurons_per_layer,
                       "batch_size": 32,
                       "epochs": 100
                   }, 
                   name=f'tune-lr_{current_lr}')
        
        # Log metrics
        metrics = {
            'MSE': model.cost_fn(X_test, y_test), 
            'RMSE': model.RMSE(X_test, y_test), 
            'R-squared': model.R_squared(X_test, y_test)
        }
        wandb.log(metrics)
        
        # Finish the current run
        wandb.finish()

        # Output to console
        print(f'lr: {current_lr}, MSE: {model.cost_fn}, RMSE: {model.RMSE}, R-squared: {model.R_squared}')


    # Tuning activation function
    for current_activation in activation:
        # Initialize MLP model with current activation function and fixed other parameters
        model = mlp.MLP(lr=1e-3,  # Fixed LR
                        activation=current_activation, 
                        optimizer=fixed_optimizer, 
                        hidden_layers=fixed_hidden_layers, 
                        neurons_per_layer=fixed_neurons_per_layer, 
                        batch_size=32, epochs=100, classification=False)

        # Train the model
        model.fit(X_train, y_train)

        # Initialize wandb for logging
        wandb.init(project='housing-regression',
                   config={
                       "learning_rate": 1e-3,  # Fixed LR
                       "activation": current_activation,
                       "optimizer": fixed_optimizer,
                       "hidden_layers": fixed_hidden_layers,
                       "neurons_per_layer": fixed_neurons_per_layer,
                       "batch_size": 32,
                       "epochs": 100
                   }, 
                   name=f'tune-activation_{current_activation}')
        
        # Log metrics
        metrics = {
            'MSE': model.cost_fn(X_test, y_test), 
            'RMSE': model.RMSE(X_test, y_test), 
            'R-squared': model.R_squared(X_test, y_test)
        }
        wandb.log(metrics)
        
        # Finish the current run
        wandb.finish()

        # Output to console
        print(f'activation: {current_activation}, MSE: {model.cost_fn}, RMSE: {model.RMSE}, R-squared: {model.R_squared}')


    # Tuning optimizer
    for current_optimizer in optimizer:
        # Initialize MLP model with current optimizer and fixed other parameters
        model = mlp.MLP(lr=1e-3,  # Fixed LR
                        activation=fixed_activation, 
                        optimizer=current_optimizer, 
                        hidden_layers=fixed_hidden_layers, 
                        neurons_per_layer=fixed_neurons_per_layer, 
                        batch_size=32, epochs=100, classification=False)

        # Train the model
        model.fit(X_train, y_train)

        # Initialize wandb for logging
        wandb.init(project='housing-regression',
                   config={
                       "learning_rate": 1e-3,  # Fixed LR
                       "activation": fixed_activation,
                       "optimizer": current_optimizer,
                       "hidden_layers": fixed_hidden_layers,
                       "neurons_per_layer": fixed_neurons_per_layer,
                       "batch_size": 32,
                       "epochs": 100
                   }, 
                   name=f'tune-optimizer_{current_optimizer}')
        
        # Log metrics
        metrics = {
            'MSE': model.cost_fn(X_test, y_test), 
            'RMSE': model.RMSE(X_test, y_test), 
            'R-squared': model.R_squared(X_test, y_test)
        }
        wandb.log(metrics)
        
        # Finish the current run
        wandb.finish()

        # Output to console
        print(f'optimizer: {current_optimizer}, MSE: {model.cost_fn}, RMSE: {model.RMSE}, R-squared: {model.R_squared}')


    # Tuning number of hidden layers
    for current_hidden_layers in hidden_layers:
        # Initialize MLP model with current hidden layers and fixed other parameters
        model = mlp.MLP(lr=1e-3,  # Fixed LR
                        activation=fixed_activation, 
                        optimizer=fixed_optimizer, 
                        hidden_layers=current_hidden_layers, 
                        neurons_per_layer=fixed_neurons_per_layer, 
                        batch_size=32, epochs=100, classification=False)

        # Train the model
        model.fit(X_train, y_train)

        # Initialize wandb for logging
        wandb.init(project='housing-regression',
                   config={
                       "learning_rate": 1e-3,  # Fixed LR
                       "activation": fixed_activation,
                       "optimizer": fixed_optimizer,
                       "hidden_layers": current_hidden_layers,
                       "neurons_per_layer": fixed_neurons_per_layer,
                       "batch_size": 32,
                       "epochs": 100
                   }, 
                   name=f'tune-hidden_layers_{current_hidden_layers}')
        
        # Log metrics
        metrics = {
            'MSE': model.cost_fn(X_test, y_test), 
            'RMSE': model.RMSE(X_test, y_test), 
            'R-squared': model.R_squared(   X_test, y_test)
        }
        wandb.log(metrics)
        
        # Finish the current run
        wandb.finish()

        # Output to console
        print(f'hidden_layers: {current_hidden_layers}, MSE: {model.cost_fn}, RMSE: {model.RMSE}, R-squared: {model.R_squared}')


    # Tuning number of neurons per layer
    for current_neurons_per_layer in neurons_per_layer:
        # Initialize MLP model with current neurons per layer and fixed other parameters
        model = mlp.MLP(lr=1e-3,  # Fixed LR
                        activation=fixed_activation, 
                        optimizer=fixed_optimizer, 
                        hidden_layers=fixed_hidden_layers, 
                        neurons_per_layer=current_neurons_per_layer, 
                        batch_size=32, epochs=100, classification=False)

        # Train the model
        model.fit(X_train, y_train)

        # Initialize wandb for logging
        wandb.init(project='housing-regression',
                   config={
                       "learning_rate": 1e-3,  # Fixed LR
                       "activation": fixed_activation,
                       "optimizer": fixed_optimizer,
                       "hidden_layers": fixed_hidden_layers,
                       "neurons_per_layer": current_neurons_per_layer,
                       "batch_size": 32,
                       "epochs": 100
                   }, 
                   name=f'tune-neurons_{current_neurons_per_layer}')
        
        # Log metrics
        metrics = {
            'MSE': model.cost_fn(X_test, y_test), 
            'RMSE': model.RMSE(X_test, y_test), 
            'R-squared': model.R_squared(X_test, y_test)
        }
        wandb.log(metrics)
        
        # Finish the current run
        wandb.finish()

        # Output to console
        print(f'neurons_per_layer: {current_neurons_per_layer}, MSE: {model.cost_fn}, RMSE: {model.RMSE}, R-squared: {model.R_squared}')


    # # Create MLP model
    # model = mlp.MLP(lr=1e-5, activation = 'sigmoid', optimizer= 'mini-batch', hidden_layers=2, neurons_per_layer=[10, 20], batch_size=32, epochs = 100, classification=False)
    

    # # print('Shape of X_train', X_train.shape)
    # # print('shape of y_train',y_train.shape)

    # model.fit(X_train, y_train)

    # # Log your scores - loss (Mean Squared Error) on the validation set using W&B.
    # # Report metrics: MSE, RMSE, R-squared.
    # # Tune your model on various hyperparameters, such as learning rate, activation
    # # functions, optimizers, and hidden layer neurons.
    # # 1. Plot the trend of loss values (MSE) with change in these hyperparameters
    # # using W&B. (5)
    # # 2. Generate a table listing all the hyperparameters tested and their corresponding
    # # metrics mentioned above. (5)
    # # 3. Report the parameters for the best model that you get (for the various
    # # values you trained the model on).
    # wandb.init(project='housing-regression',config={"learning rate " : 1e-5,
    #                                                 "epochs": 100,
    #                                                 "hidden_layers": 2,
    #                                                 "neurons_per_layer": [10, 20],
    #                                                 "batch_size": 32}, name='housing-regression')
    # # wandb.log({'loss': model.loss})


    # wandb.log({'MSE': model.cost_fn, })
    # # wandb.log({'RMSE': model.RMSE})
    # # wandb.log({'R-squared': model.R_squared})
    # # wandb.finish()

tune_mlp_for_regression(train, test)


# test_mlp_for_regression(train, test)
