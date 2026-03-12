
import pickle
import os
from django.shortcuts import render
import pandas as pd
from sklearn.linear_model import LinearRegression

# Train model once when server starts
data = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'battery_anxiety.csv'))
X = data[['battery_percentage']]
y = data['anxiety_level']

model = LinearRegression()
model.fit(X, y)

def home(request):
    prediction = None
    if request.method == "POST":
        battery = float(request.POST.get("battery"))
        prediction = round(model.predict([[battery]])[0], 2)
    return render(request, "index.html", {"prediction": prediction})
