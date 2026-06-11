import pickle


with open("saved_model.pkl", "rb") as file:
    model = pickle.load(file)


hours = float(input("Enter study hours: "))


prediction = model.predict([[hours]])

print(f"\nPredicted Marks: {prediction[0]:.2f}")