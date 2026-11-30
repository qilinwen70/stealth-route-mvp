#!/usr/bin/env python3
import os
import subprocess

from flask import Flask, jsonify, render_template, request, send_from_directory

ROOT = "/home/wql/stealth_route_mvp"
app = Flask(__name__)


def run(cmd, timeout=180):
    try:
        p = subprocess.run(
            cmd,
            cwd=ROOT,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {"code": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except Exception as exc:
        return {"code": -1, "stdout": "", "stderr": repr(exc)}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/cpp", methods=["POST"])
def cpp():
    secret = (request.get_json(force=True) or {}).get("secret", "HELLO")
    return jsonify(run(f'make >/dev/null && ./build/stealth_route_mvp --secret "{secret}"'))


@app.route("/api/eval", methods=["POST"])
def evaluate():
    return jsonify(
        run(
            ".venv/bin/python ml/recalibrate_eval.py "
            "--real datasets/real_traffic.csv "
            "--generated datasets/ipd_markov_generated.csv "
            "--report results/web_eval.json"
        )
    )


@app.route("/api/plots", methods=["POST"])
def plots():
    return jsonify(run(".venv/bin/python ml/make_plots.py"))


@app.route("/api/mininet", methods=["POST"])
def mininet():
    return jsonify(run("sudo -n python2 mininet/stego_test.py", timeout=120))


@app.route("/api/status")
def status():
    ryu = subprocess.run(
        "ss -ltn | grep 6653 || true", shell=True, capture_output=True, text=True
    ).stdout.strip()
    return jsonify({"ryu_listening": bool(ryu)})


@app.route("/charts/<path:name>")
def chart(name):
    return send_from_directory(os.path.join(ROOT, "results", "figures"), name)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
