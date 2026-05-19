import pandas as pd

df = pd.read_csv("dataset/reviews.csv")

print(df.shape)
print(df["sentiment"].value_counts())