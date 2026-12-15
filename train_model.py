import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

data = pd.read_csv("ckd_dataset.csv")
data.replace({'yes': 1, 'no': 0, 'ckd': 1, 'notckd': 0, 'normal': 0, 'abnormal': 1, 'good': 0, 'poor': 1, 'present':1, 'notpresent':0}, inplace=True)

X = data.drop('class', axis=1)
y = data['class']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier()
model.fit(X_train, y_train)

with open("ckd_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved!")