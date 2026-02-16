from flask import Flask, request, jsonify
from flask_cors import CORS
import tempfile, os
from pipeline import predict_from_image_path

app = Flask(__name__)
CORS(app)

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        file.save(tmp.name)
        img_path = tmp.name

    try:
        result = predict_from_image_path(img_path)
        return jsonify(result), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        os.remove(img_path)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=True)
