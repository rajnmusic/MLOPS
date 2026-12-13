
import pandas as pd
from sklearn.model_selection import train_test_split

# Load data
df = pd.read_csv("tourism_project/data/tourism.csv")

# Drop ID column
df.drop(columns=["CustomerID"], inplace=True)

# Features and target
X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# Stratified split to preserve class distribution
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Save datasets
Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared successfully!")
print(f"Training Samples: {len(Xtrain)}")
print(f"Testing Samples: {len(Xtest)}")
