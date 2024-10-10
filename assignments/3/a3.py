# 2.1
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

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
normalized_data = NormalizeAndStandardize(data)
print(normalized_data.info())
print('No of null count:', normalized_data.isnull().sum().sum())
normalized_data['quality'] = data['quality']
print(normalized_data['quality'].value_counts())
#Null count is 0, so no missing values


