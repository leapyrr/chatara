import pandas as pd

df=pd.read_csv("Mental_Health_FAQ.csv")
print(df.head())
print(df.shape)
print(df.columns)
print(df['Questions'][0])
