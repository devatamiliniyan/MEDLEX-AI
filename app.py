"""
MedLex — Flask Entry Point
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Voice-enabled symptom-based disease prediction web application.

Run:
    flask run
    # or
    python app.py
"""

import os
import logging

from flask import Flask, jsonify
from flask_session import Session
from dotenv import load_dotenv

load_dotenv()  # Load .env file (GROQ_API_KEY, SECRET_KEY)

from config import SESSION_TTL


def create_app() -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")

    # ── Secret key ────────────────────────────────────────────────────────────
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "medlex-dev-secret-change-in-prod")

    # ── Flask-Session (filesystem backend) ────────────────────────────────────
    app.config["SESSION_TYPE"] = "filesystem"
    app.config["SESSION_FILE_DIR"] = os.path.join(os.path.dirname(__file__), ".flask_session")
    app.config["SESSION_PERMANENT"] = False
    app.config["PERMANENT_SESSION_LIFETIME"] = SESSION_TTL
    Session(app)

    # ── Register blueprints ───────────────────────────────────────────────────
    from routes.predict import predict_bp
    from routes.info import info_bp
    from routes.pages import pages_bp
    from routes.hospitals import hospitals_bp

    app.register_blueprint(predict_bp)
    app.register_blueprint(info_bp)
    app.register_blueprint(pages_bp)
    app.register_blueprint(hospitals_bp)

    # ── Startup loaders ───────────────────────────────────────────────────────
    @app.before_request
    def _load_once():
        """Load KnowledgeBase and ModelLoader into app.config on first request."""
        if app.config.get("_STARTUP_DONE"):
            return
        app.config["_STARTUP_DONE"] = True
        _load_knowledge_base(app)
        _load_model(app)

    # ── Global error handler ──────────────────────────────────────────────────
    @app.errorhandler(Exception)
    def handle_exception(exc):
        logging.exception("Unhandled exception: %s", exc)
        return jsonify({"error": "An internal error occurred. Please try again."}), 500

    return app


def _load_knowledge_base(app: Flask) -> None:
    """Attempt to load KnowledgeBase; store in app.config['KB']."""
    try:
        from data.loader import KnowledgeBase
        app.config["KB"] = KnowledgeBase()
        app.logger.info("KnowledgeBase loaded successfully.")
    except Exception as exc:
        app.logger.warning("KnowledgeBase not available: %s", exc)
        app.config["KB"] = None


def _load_model(app: Flask) -> None:
    """Attempt to load ModelLoader; store in app.config['ML']."""
    try:
        from data.model_loader import ModelLoader
        app.config["ML"] = ModelLoader()
        app.logger.info("ModelLoader loaded successfully.")
    except Exception as exc:
        app.logger.warning("ModelLoader not available: %s", exc)
        app.config["ML"] = None


# ── Dev server entry point ────────────────────────────────────────────────────
app = create_app()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app.run(debug=True, host="0.0.0.0", port=5000)
