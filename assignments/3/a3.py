# 2.1
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../..')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import models.MLP.mlp as mlp

import wandb

# sys.path.append(os.path.abspath(os.path.join('..', '..', 'models', 'MLP')))
# Load the data
data = pd.read_csv(r'C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\data\external\WineQT.csv')

# 2.2.1 Description and distribution of data
def describe_data(data):
    data = data.drop(columns=['Id'])
    labels = data.columns
    print(labels)
    data = data.to_numpy()
    print("Data description:")
    fig, axes = plt.subplots(2, 2, figsize=(20, 10))

    # mean of each column
    mean = {}
    for i in range(data.shape[1]):
        mean[labels[i]] = np.mean(data[:, i])
    axes[0,0].bar(mean.keys(), mean.values())
    axes[0,0].set_title("Mean of each column")
    # rotate x-axis labels
    plt.setp(axes[0,0].xaxis.get_majorticklabels(), rotation=45)
    


    # # variance of each column
    # var = {}
    # for i in range(data.shape[1]):
    #     var[labels[i]] = np.var(data[:, i])
    # axes[0,1].bar(var.keys(), var.values())
    # axes[0,1].set_title("Variance of each column")
    # # rotate x-axis labels
    # plt.setp(axes[0,1].xaxis.get_majorticklabels(), rotation=45)

    # standard deviation of each column
    std = {}
    for i in range(data.shape[1]):
        std[labels[i]] = np.std(data[:, i])
    axes[0,1].bar(std.keys(), std.values())
    axes[0,1].set_title("Standard deviation of each column")
    # rotate x-axis labels
    plt.setp(axes[0,1].xaxis.get_majorticklabels(), rotation=45)

    # min of each column
    min_val = {}
    for i in range(data.shape[1]):
        min_val[labels[i]] = np.min(data[:, i])
    axes[1,0].bar(min_val.keys(), min_val.values())
    axes[1,0].set_title("Min of each column")
    # rotate x-axis labels
    plt.setp(axes[1,0].xaxis.get_majorticklabels(), rotation=45)

    # max of each column
    max_val = {}
    for i in range(data.shape[1]):
        max_val[labels[i]] = np.max(data[:, i])
    axes[1,1].bar(max_val.keys(), max_val.values())
    axes[1,1].set_title("Max of each column")
    # rotate x-axis labels
    plt.setp(axes[1,1].xaxis.get_majorticklabels(), rotation=45)

    #plot all attributes min, mac, mean, std in a single bar graph

    fig, ax = plt.subplots(figsize=(20, 10))
    barWidth = 0.2
    r1 = np.arange(len(mean))
    r2 = [x + barWidth for x in r1]
    r3 = [x + barWidth for x in r2]
    r4 = [x + barWidth for x in r3]
    ax.bar(r1, mean.values(), color='b', width=barWidth, edgecolor='grey', label='mean')
    ax.bar(r2, std.values(), color='r', width=barWidth, edgecolor='grey', label='std')
    ax.bar(r3, min_val.values(), color='g', width=barWidth, edgecolor='grey', label='min')
    ax.bar(r4, max_val.values(), color='y', width=barWidth, edgecolor='grey', label='max')
    ax.set_xticks([r + 0.1 for r in range(len(mean))])
    ax.set_xticklabels(mean.keys())
    #rotate x-axis labels
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
    ax.set_title("Mean, std, min, max of each column")
    ax.legend()


    plt.show()

def draw_distribution(data):
    fig, axes = plt.subplots(6,2, figsize=(20, 10))
    data = data.drop(columns=['Id'])
    labels = data.columns
    data = data.to_numpy()
    for i in range(data.shape[1]):
        axes[i%6, i//6].hist(data[:, i], bins=20)
        axes[i%6, i//6].set_title(labels[i])
    plt.show()

def NormalizeAndStandardize(data):
    data = data.drop(columns=['Id'])
    labels = data.columns
    data = data.to_numpy()
    for i in range(data.shape[1]):
        # data[:, i] = (data[:, i] - np.mean(data[:, i]))/np.std(data[:, i])
        data[:, i] = (data[:, i] - np.min(data[:, i]))/(np.max(data[:, i]) - np.min(data[:, i]))
    return pd.DataFrame(data, columns=labels)

# describe_data(data)
# draw_distribution(data)

# 2.2.2 Normalization and Standardization
def q2_2_2():
    normalized_data = NormalizeAndStandardize(data)
    print(normalized_data.info())
    print('No of null count:', normalized_data.isnull().sum().sum())
    normalized_data['quality'] = data['quality']
    print(normalized_data['quality'].value_counts())
#Null count is 0, so no missing values


def wandb_init():
    wandb.init(project='SMAI', entity='vishnusaireddy502')


def wandb_log(wandb, data, labels):
    wandb.log({labels[i]: data[i] for i in range(len(data))})

def calculate_metrics_for_classification(y_true, y_pred):
    tp = 0
    fp = 0
    tn = 0
    fn = 0

    # print('y_true:',y_true)
    # print('y_pred:',y_pred)
    for i in range(y_true.shape[0]):
        for j in range(y_true.shape[1]):
            if y_true[i,j] == 1 and y_pred[i,j] == 1:
                tp += 1
            elif y_true[i,j] == 0 and y_pred[i, j] == 1:
                fp += 1
            elif y_true[i, j] == 1 and y_pred[i, j] == 0:
                fn += 1
            else:
                tn += 1
    print(f'TP: {tp} FP: {fp} TN: {tn} FN: {fn}')
    precision = tp/(tp + fp + 1e-10)
    recall = tp/(tp + fn + 1e-10)
    f1 = 2*precision*recall/(precision + recall + 1e-10)
    accuracy = (tp + tn)/(tp + tn + fp + fn + 1e-10)
    return f1, precision, recall, accuracy

def mlp_test(data):
    normalized_data = NormalizeAndStandardize(data)
    normalized_data['quality'] = data['quality']
    data = normalized_data    

    labels = data.columns
    y = data['quality']
    y = pd.get_dummies(y)  # One-hot encoding
    X = data.drop(columns=['quality'])

    X = X.to_numpy()
    y = y.to_numpy()

    # Create an MLP instance
    model = mlp.MLP(
        lr=1e-4, 
        activation='tanh', 
        optimizer='mini-batch', 
        hidden_layers=2, 
        neurons_per_layer=[10, 20], 
        batch_size=32, 
        epochs=100, 
        classification=True
    )

    # Fit the model to the data
    print('Gradient check:')
    model.fit(X, y)
    model.gradient_check(X, y)

    # Predict the output
    print('Predicting:')
    y_pred = model.predict(X)
    print(y_pred)

    # Calculate the accuracy
    print('Calculating metrics:')
    y_pred_temp = model.forward(X)
    # assign 0 to all values except the max value
    y_pred = np.zeros_like(y_pred_temp)
    y_pred[np.arange(len(y_pred_temp)), np.argmax(y_pred_temp, axis=1)] = 1

    y_true = y
    y_true = np.where(y_true == True, 1, 0)



    f1, precision, recall, accuracy = calculate_metrics_for_classification(y_true, y_pred)

    print(f'F1: {f1} Precision: {precision} Recall: {recall} Accuracy: {accuracy}')


def wandb_log_metrics(wandb, f1, precision, recall, accuracy, hyperparameters, name):
    # Create a pandas DataFrame to store the metrics
    df = pd.DataFrame({
        'Metric': ['F1', 'Precision', 'Recall', 'Accuracy'],
        'Value': [f1, precision, recall, accuracy]
    })
    
    # Convert the DataFrame to a wandb Table
    table = wandb.Table(dataframe=df)
    
    # Log the wandb Table
    wandb.log({f"{name} Results": table})
    
    # Create and log a bar chart
    bar_chart = wandb.plot.bar(
        table, 
        "Metric", 
        "Value", 
        title=f"{name.capitalize()} - {hyperparameters}"
    )
    wandb.log({f"{name}_barchart_{hyperparameters}": bar_chart})


def hyper_parametre_turning(data):
    wandb.init(project='SMAI', config={
        "learning_rate": 0.02,
        "architecture": "MLP",
        "dataset": "WineQT",
        "epochs": 100,
        "hidden_layers": 2,
        "neurons_per_layer": [10, 20],
        "batch_size": 32
    })

    normalized_data = NormalizeAndStandardize(data)
    normalized_data['quality'] = data['quality']
    data = normalized_data
    labels = data.columns
    y = data['quality']
    y = pd.get_dummies(y)  # One-hot encoding
    X = data.drop(columns=['quality'])
    # spliting to train and test

    train_num = int(len(X)*0.8)

    X_test = X[train_num:]
    y_test = y[train_num:]

    X_test = X_test.to_numpy()
    y_test = y_test.to_numpy()

    X = X[0:train_num]
    y = y[0:train_num]

    X = X.to_numpy()
    y = y.to_numpy()

    

    # print('X_test len:',train_num, len(X))

    
    # Hyperparameter tuning
    # learning rate
    lrs = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
    for lr in lrs:
        model = mlp.MLP(
            lr=lr, 
            activation='tanh', 
            optimizer='mini-batch', 
            hidden_layers=2, 
            neurons_per_layer=[10, 20], 
            batch_size=32, 
            epochs=100, 
            classification=True
        )
        model.fit(X, y)
        y_pred_temp = model.forward(X_test)
        # assign 0 to all values except the max value
        y_pred = np.zeros_like(y_pred_temp)
        y_pred[np.arange(len(y_pred_temp)), np.argmax(y_pred_temp, axis=1)] = 1
        y_true = y_test
        y_true = np.where(y_true == True, 1, 0)
        f1, precision, recall, accuracy = calculate_metrics_for_classification(y_true, y_pred)
        wandb_log_metrics(wandb, f1, precision, recall, accuracy, hyperparameters = lr, name='learning_rate')

    # activation
    activations = ['relu', 'tanh', 'sigmoid']
    for activation in activations:
        model = mlp.MLP(
            lr=1e-4, 
            activation=activation, 
            optimizer='mini-batch', 
            hidden_layers=2, 
            neurons_per_layer=[10, 20], 
            batch_size=32, 
            epochs=100, 
            classification=True
        )
        model.fit(X, y)

        y_pred_temp = model.forward(X_test)
        # assign 0 to all values except the max value
        y_pred = np.zeros_like(y_pred_temp)
        y_pred[np.arange(len(y_pred_temp)), np.argmax(y_pred_temp, axis=1)] = 1
        y_true = y_test
        y_true = np.where(y_true == True, 1, 0)
        f1, precision, recall, accuracy = calculate_metrics_for_classification(y_true, y_pred)
        wandb_log_metrics(wandb, f1, precision, recall, accuracy, hyperparameters = activation, name='activation')

    # optimizer
    optimizers = ['mini-batch', 'sgd', 'batch']
    for optimizer in optimizers:
        model = mlp.MLP(
            lr=1e-4, 
            activation='tanh', 
            optimizer=optimizer, 
            hidden_layers=2, 
            neurons_per_layer=[10, 20], 
            batch_size=32, 
            epochs=100, 
            classification=True
        )
        model.fit(X, y)
        y_pred_temp = model.forward(X_test)
        # assign 0 to all values except the max value
        y_pred = np.zeros_like(y_pred_temp)
        y_pred[np.arange(len(y_pred_temp)), np.argmax(y_pred_temp, axis=1)] = 1
        y_true = y_test
        y_true = np.where(y_true == True, 1, 0)
        f1, precision, recall, accuracy = calculate_metrics_for_classification(y_true, y_pred)
        wandb_log_metrics(wandb, f1, precision, recall, accuracy, hyperparameters = optimizer, name='optimizer')

# 2.5
def eval_single_label(data):
    normalized_data = NormalizeAndStandardize(data)
    normalized_data['quality'] = data['quality']
    data = normalized_data
    labels = data.columns
    y = data['quality']
    y = pd.get_dummies(y)  # One-hot encoding
    X = data.drop(columns=['quality'])
    # spliting to train and test

    train_num = int(len(X)*0.8)

    X_test = X[train_num:]
    y_test = y[train_num:]

    X_test = X_test.to_numpy()
    y_test = y_test.to_numpy()

    X = X[0:train_num]
    y = y[0:train_num]

    X = X.to_numpy()
    y = y.to_numpy()

    model = mlp.MLP(
        lr=0.01, 
        activation='tanh', 
        optimizer='mini-batch', 
        hidden_layers=2, 
        neurons_per_layer=[10, 20], 
        batch_size=32, 
        epochs=100, 
        classification=True
    )

    model.fit(X, y)

    y_pred_temp = model.forward(X_test)
    # assign 0 to all values except the max value
    y_pred = np.zeros_like(y_pred_temp)
    y_pred[np.arange(len(y_pred_temp)), np.argmax(y_pred_temp, axis=1)] = 1
    y_true = y_test
    y_true = np.where(y_true == True, 1, 0)
    f1, precision, recall, accuracy = calculate_metrics_for_classification(y_true, y_pred)
    print(f'F1: {f1} Precision: {precision} Recall: {recall} Accuracy: {accuracy}')


# 2.5) In this section, we will analyze the impact of non-linearity, learning rate, and
# batch size on the convergence of the model using a fixed network architecture.
# Using the best-performing model identified in section 2.2, conduct the following
# experiments:
# 1. Effect of Non-linearity: Select four activation functions and vary only
# these functions while keeping other hyperparameters constant. Plot the
# loss versus the number of epochs for each activation function on a single
# graph. (5)
# 2. Effect of Learning Rate: Choose four learning rates and vary only
# these rates while keeping other hyperparameters constant. Plot the loss
# versus the number of epochs for each learning rate on a single graph. (5)
# 3. Effect of Batch Size: Select four batch sizes and vary only these sizes
# while keeping other hyperparameters constant and the optimiser as minibatch.
# Plot the loss versus the number of epochs for each batch size on a
# single graph. (5)
# Finally, report your observations regarding the influence of each factor on the
# model’s convergence.
def q2_5(data):
    model = mlp.MLP(lr=0.01, activation='tanh', optimizer='mini-batch', hidden_layers=2, neurons_per_layer=[10, 20], batch_size=32, epochs=100, classification=True)

    normalized_data = NormalizeAndStandardize(data)
    normalized_data['quality'] = data['quality']
    data = normalized_data
    labels = data.columns
    y = data['quality']
    y = pd.get_dummies(y)  # One-hot encoding
    X = data.drop(columns=['quality'])
    # spliting to train and test

    train_num = int(len(X)*0.8)

    X_test = X[train_num:]
    y_test = y[train_num:]

    X_test = X_test.to_numpy()
    y_test = y_test.to_numpy()

    X = X[0:train_num]
    y = y[0:train_num]

    X = X.to_numpy()
    y = y.to_numpy()

    # Effect of Non-linearity
    activations = ['relu', 'tanh', 'sigmoid']
    for activation in activations:
        model.activation = activation
        model.fit(X, y, plot=True)
    
    # Effect of Learning Rate
    lrs = [1e-1, 1e-2, 1e-3, 1e-4]
    for lr in lrs:
        model.lr = lr
        model.fit(X, y, plot=True)

    # Effect of Batch Size
    batch_sizes = [8, 16, 32, 64]
    for batch_size in batch_sizes:
        model.batch_size = batch_size
        model.fit(X, y, plot=True)

    
# Run the test with the dataset
data = pd.read_csv(r'C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\data\external\WineQT.csv')
# ad_data = pd.read_csv(r'C:\harddrivebackup\IIITH\5th sem\SMAI\Assignments\smai-m24-assignments-vishnusaireddy502\data\external\advertisement.csv')
# mlp_test(data)
eval_single_label(data)
# describe_data(ad_data)
