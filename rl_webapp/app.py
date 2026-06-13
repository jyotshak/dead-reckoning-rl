# app.py
from flask import Flask, jsonify, send_from_directory
from model import GameState, GameStateLSTM

app = Flask(__name__, static_folder="static")

states = {
    "ff": GameState(
        model_path  = "v2_multigrid_2.4M.pt",
        prerun_path = "prerun_state.npy",
        seed        = 123,
    ),
    "lstm": GameStateLSTM(
        model_path = "lstm_multigrid_full.pt",
        seed       = 123,
    ),
}
active = "ff"

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/step")
def step():
    return jsonify(states[active].step())

@app.route("/reset")
def reset():
    return jsonify(states[active].reset())

@app.route("/state")
def get_state():
    return jsonify(states[active]._get_render_data(0, False, {}))

@app.route("/model/<name>")
def select_model(name):
    global active
    if name not in states:
        return jsonify({"error": "unknown model"}), 404
    active = name
    return jsonify(states[active].reset())

if __name__ == "__main__":
    app.run(debug=False, port=5000)