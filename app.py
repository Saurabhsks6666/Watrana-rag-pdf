"""
Watrana PDF RAG — Flask Web Server
"""

from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
import os

from rag_engine import ask_question, rebuild_index, get_stats

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "watrana-rag-secret-2024")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/ask", methods=["POST"])
def api_ask():
    data = request.get_json()
    if not data or not data.get("question"):
        return jsonify({"error": "Question is required"}), 400
    question = data["question"].strip()
    if len(question) > 500:
        return jsonify({"error": "Question too long (max 500 chars)"}), 400
    result = ask_question(question)
    return jsonify(result)


@app.route("/api/rebuild", methods=["POST"])
def api_rebuild():
    try:
        result = rebuild_index()
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/stats", methods=["GET"])
def api_stats():
    return jsonify(get_stats())


if __name__ == "__main__":
    print("\n🚀 Watrana PDF RAG System starting...")
    print("🌐 Open: http://localhost:5000")
    print("⏹  Stop: Ctrl+C\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
