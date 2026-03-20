from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load files
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
encoders = pickle.load(open("encoders.pkl", "rb"))
target_encoder = pickle.load(open("target_encoder.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    # Get values from form
    gender = request.form['Gender']
    customer_type = request.form['Customer Type']
    travel_type = request.form['Type of Travel']
    flight_class = request.form['Class']

    age = int(request.form['Age'])
    distance = int(request.form['Flight Distance'])
    inflight_service = int(request.form['In-flight Service'])
    seat_comfort = int(request.form['Seat Comfort'])

    # Encode categorical values using saved encoders
    gender = encoders['Gender'].transform([gender])[0]
    customer_type = encoders['Customer Type'].transform([customer_type])[0]
    travel_type = encoders['Type of Travel'].transform([travel_type])[0]
    flight_class = encoders['Class'].transform([flight_class])[0]

    # Correct feature order (MUST match training)
    input_data = np.array([[gender, customer_type, travel_type, flight_class,
                            age, distance, inflight_service, seat_comfort]])

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)

    # Convert result back to text
    result = target_encoder.inverse_transform(prediction)[0]

    return render_template('index.html', prediction_text="Prediction: " + result)

if __name__ == "__main__":
    app.run(debug=True)
