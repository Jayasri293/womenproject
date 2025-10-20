from flask import Flask, render_template, request
import joblib
import os

app = Flask(__name__)

# Load the trained model
model_path = os.path.join("model", "career_model.pkl")
model = joblib.load(model_path)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        try:
            # Get only the 5 features that your model was trained on
            input_features = [
                float(request.form.get("math")),
                float(request.form.get("science")),
                float(request.form.get("creative")),
                float(request.form.get("helping")),
                float(request.form.get("technology"))
            ]
            prediction = model.predict([input_features])[0]
        except Exception as e:
            prediction = f"Error: {str(e)}"
    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
