import pandas as pd

df = pd.read_csv('drift_project/fraudTest.csv')
subset = df.head(4000)
subset.to_csv('drift_project/new fraud test.csv', index=False)