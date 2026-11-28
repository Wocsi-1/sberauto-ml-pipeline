"""Flask API. Запуск: python app.py"""
from flask import Flask, request, jsonify
from predict import predict

app = Flask(__name__)


@app.route("/predict", methods=["POST", "GET"])
def predict_route():
    data = request.get_json(silent=True) or request.args.to_dict()
    return jsonify(predict(data))


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)