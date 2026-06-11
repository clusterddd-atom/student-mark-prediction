import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import pickle


data = pd.read_csv("students_marks.csv")


X = data[["Study_Hours"]]
y = data["Marks"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = LinearRegression()
model.fit(X_train, y_train)


predictions = model.predict(X_test)

print("Model Evaluation")
print("----------------")
print("MAE:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))


with open("saved_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel saved as saved_model.pkl")