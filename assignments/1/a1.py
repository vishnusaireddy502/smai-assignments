import pandas as pd
data = pd.read_csv(r'data\external\spotify.csv')
# print(data.loc['explicit' == True])
print(data.iloc[1:2])
print()