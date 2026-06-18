import tkinter as tk
from tkinter import messagebox
import joblib
import matplotlib.pyplot as plt
from data_mnist import load_and_split_data

# Load saved model
model = joblib.load("results/final_model.pkl")

# Load test data
client_data, X_test, y_test = load_and_split_data()

index = 0

def show_image():
    global index

    plt.imshow(X_test[index].reshape(28,28), cmap='gray')
    plt.title("Test Digit")
    plt.show()

def predict_digit():
    global index

    pred = model.predict([X_test[index]])[0]
    actual = y_test[index]

    result_label.config(
        text=f"Predicted Digit: {pred}\nActual Digit: {actual}"
    )

def next_image():
    global index

    index += 1
    if index >= len(X_test):
        index = 0

    result_label.config(text="New Image Loaded")

# GUI Window
root = tk.Tk()
root.title("Secure Federated Learning Digit Predictor")
root.geometry("500x400")

title = tk.Label(root,
                 text="Digit Prediction Demo",
                 font=("Arial", 18, "bold"))
title.pack(pady=20)

btn1 = tk.Button(root,
                 text="Show Digit Image",
                 font=("Arial", 12),
                 command=show_image)
btn1.pack(pady=10)

btn2 = tk.Button(root,
                 text="Predict Digit",
                 font=("Arial", 12),
                 command=predict_digit)
btn2.pack(pady=10)

btn3 = tk.Button(root,
                 text="Next Image",
                 font=("Arial", 12),
                 command=next_image)
btn3.pack(pady=10)

result_label = tk.Label(root,
                        text="",
                        font=("Arial", 14))
result_label.pack(pady=30)

root.mainloop()