import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

data = {
    "Allocated_R": [2, 1, 3, 4, 2, 5, 1, 2, 3, 4],
    "Requested_R": [3, 2, 4, 4, 3, 6, 2, 3, 5, 5],
    "Total_R": [6, 5, 7, 8, 5, 9, 4, 6, 8, 9],
    "Process_Waiting": [0, 0, 1, 1, 0, 1, 0, 0, 1, 1]
}

df = pd.DataFrame(data)
print("Sample Dataset:\n", df)

X = df[["Allocated_R", "Requested_R", "Total_R"]]
y = df["Process_Waiting"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nAccuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")

new_state = np.array([[3, 5, 8]])
pred = model.predict(new_state)

if pred[0] == 1:
    print("\nDeadlock risk detected! Consider resource reallocation.")
else:
    print("\nSystem is in a safe state.")
