"""Flask API and static frontend."""
import csv
import hashlib
import io
import json
import logging
import tempfile
from functools import lru_cache
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file, send_from_directory
from werkzeug.exceptions import HTTPException

from . import analyzer, aspects, config, db, evaluate, qa, report, sentiment
from .extract import ExtractionError
from .retrieval import Index, passages

log = logging.getLogger("findocai")
SAMPLES = ["Northwind_Q1_FY26.pdf", "Northwind_Q2_FY26.pdf"]


def create_app():
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024
    # Reject other Host names so a hostile web page cannot reach the local server (DNS rebinding).
    app.config["TRUSTED_HOSTS"] = ["127.0.0.1", "localhost"]

    @app.before_request
    def require_app_header():
        # Browsers will not let another site add this header without permission we never grant.
        if request.method in ("POST", "DELETE") and request.headers.get("X-FinDocAI") != "1":
            abort(403, "Missing X-FinDocAI header.")

    @app.after_request
    def headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:")
        return response

    @app.errorhandler(Exception)
    def on_error(exc):
        if isinstance(exc, HTTPException):
            message = ("The file is larger than %d MB." % config.MAX_UPLOAD_MB) if exc.code == 413 else exc.description
            return jsonify(error=message), exc.code
        if isinstance(exc, ExtractionError):
            return jsonify(error=str(exc)), 422
        log.exception("Unhandled error")
        return jsonify(error="Something failed on the server. Check the terminal for details."), 500

    def document(doc_id):
        doc = db.get(doc_id)
        if not doc:
            abort(404, "That document no longer exists.")
        return doc

    def ingest(path, name):
        digest = hashlib.sha256(Path(path).read_bytes() + sentiment.get_engine().name.encode()).hexdigest()
        existing = db.find(digest)
        if existing:
            return existing
        return db.save(analyzer.analyse_file(path, name), digest)

    @lru_cache(maxsize=16)
    def index_for(doc_id, created):
        return Index(passages(db.get(doc_id)["chunks"]))

    @app.get("/")
    def home():
        return send_from_directory(config.FRONTEND_DIR, "index.html")

    @app.get("/<any('styles.css','app.js'):name>")
    def asset(name):
        return send_from_directory(config.FRONTEND_DIR, name)

    @app.get("/api/status")
    def status():
        return jsonify(engine=sentiment.get_engine().name, llm=config.LLM_MODEL if qa.llm_enabled() else None,
                       max_mb=config.MAX_UPLOAD_MB)

    @app.get("/api/documents")
    def documents():
        return jsonify(db.listing())

    @app.post("/api/documents")
    def upload():
        files = request.files.getlist("file")
        if not files or not files[0].filename:
            abort(400, "Choose a file to upload.")
        ids = []
        for file in files[:8]:
            name = Path(file.filename.replace("\\", "/")).name[:160]
            suffix = Path(name).suffix.lower()
            if suffix not in config.ALLOWED_SUFFIXES:
                raise ExtractionError("%s: use a PDF, DOCX, TXT or MD file." % name)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / ("upload" + suffix)
                file.save(path)
                ids.append(ingest(path, name))
        return jsonify(ids=ids), 201

    @app.post("/api/samples")
    def samples():
        return jsonify(ids=[ingest(config.SAMPLES_DIR / n, n) for n in SAMPLES]), 201

    @app.get("/api/documents/<int:doc_id>")
    def one(doc_id):
        doc = document(doc_id)
        doc.pop("chunks")
        return jsonify(doc)

    @app.delete("/api/documents/<int:doc_id>")
    def remove(doc_id):
        if not db.delete(doc_id):
            abort(404, "That document no longer exists.")
        return jsonify(ok=True)

    @app.post("/api/documents/<int:doc_id>/ask")
    def ask(doc_id):
        question = str((request.get_json(silent=True) or {}).get("question", "")).strip()[:500]
        if not question:
            abort(400, "Type a question first.")
        doc = document(doc_id)
        return jsonify(qa.answer(question, doc["chunks"], doc["sentences"], index_for(doc_id, doc["created"])))

    @app.post("/api/documents/<int:doc_id>/llm-summary")
    def llm_summary(doc_id):
        if not qa.llm_enabled():
            abort(400, "No language model is configured. See the README.")
        try:
            return jsonify(summary=qa.llm_summary(document(doc_id)["sentences"]))
        except HTTPException:
            raise
        except Exception as exc:
            log.warning("LLM summary failed: %s", exc)
            abort(502, "The language model did not respond.")

    @app.post("/api/analyse-text")
    def analyse_text():
        text = str((request.get_json(silent=True) or {}).get("text", "")).strip()[:2000]
        if not text:
            abort(400, "Type a sentence first.")
        result = sentiment.classify([text])[0]
        result["aspects"] = aspects.tag_aspects(text)
        result["flags"] = aspects.risk_flags([{**result, "id": 0, "page": 1, "section": "", "text": text}])
        return jsonify(result)

    @app.get("/api/documents/<int:doc_id>/report.pdf")
    def pdf_report(doc_id):
        doc = document(doc_id)
        return send_file(report.build(doc), mimetype="application/pdf", as_attachment=True,
                         download_name="FinDocAI_report_%d.pdf" % doc_id)

    @app.get("/api/documents/<int:doc_id>/sentences.csv")
    def csv_export(doc_id):
        doc = document(doc_id)
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["page", "section", "label", "confidence", "aspects", "text"])

        def safe(value):  # stop spreadsheet formula injection
            return "'" + value if value.startswith(("=", "+", "-", "@")) else value

        for s in doc["sentences"]:
            writer.writerow([s["page"], safe(s["section"]), s["label"], s["confidence"],
                             "; ".join(s["aspects"]), safe(s["text"])])
        return send_file(io.BytesIO(out.getvalue().encode("utf-8-sig")), mimetype="text/csv",
                         as_attachment=True, download_name="FinDocAI_sentences_%d.csv" % doc_id)

    @lru_cache(maxsize=1)
    def evaluation_cache():
        suite = config.ROOT / "evaluation_results" / "suite.json"
        try:  # results of `python -m backend.evaluate --suite`, if you have run it
            saved = json.loads(suite.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = None
        return {"sentiment": evaluate.evaluate_sentiment(finbert=False), "retrieval": evaluate.evaluate_retrieval(),
                "suite": saved}

    @app.get("/api/evaluation")
    def evaluation():
        return jsonify(evaluation_cache())

    return app
