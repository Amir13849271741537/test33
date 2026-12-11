from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request
from fetch_real_papers import seed_initial_real_corpus
from run_unified_syllabus import _run_all_nine_modules, load_candidate_papers


DB_PATH = Path("out/research_studio.db")
app = Flask(__name__)


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return response


def _ensure_ready() -> None:
    if not DB_PATH.exists():
        seed_initial_real_corpus(DB_PATH, max_records=1000)


@app.route("/api/health", methods=["GET"])
def health():
    _ensure_ready()
    return jsonify({"status": "ok", "app": "ARTEX", "db_exists": DB_PATH.exists()})


@app.route("/api/papers", methods=["GET"])
def get_papers():
    _ensure_ready()
    q = str(request.args.get("q") or request.args.get("query") or "EEG emotion recognition using transformers").strip()
    top_k = int(request.args.get("top_k") or request.args.get("limit") or 20)
    top_k = max(1, min(100, top_k))
    template_style = str(request.args.get("template") or "IEEE").strip()
    doc_type = str(request.args.get("doc_type") or "All").strip()
    fetch_live = str(request.args.get("fetch_live") or "true").lower() in ("1", "true", "yes")

    papers: list[dict[str, Any]] = load_candidate_papers(
        db_path=DB_PATH,
        query=q,
        template_style=template_style,
        top_k=top_k,
        fetch_live=fetch_live,
        doc_type_filter=doc_type,
    )
    return jsonify(
        {
            "app": "ARTEX",
            "query": q,
            "count": len(papers),
            "papers": papers,
        }
    )


@app.route("/api/modules", methods=["GET", "POST"])
def run_modules():
    _ensure_ready()
    payload = request.get_json(silent=True) if request.method == "POST" else {}
    if not isinstance(payload, dict):
        payload = {}

    q = str(payload.get("query") or request.args.get("query") or "EEG emotion recognition using transformers").strip()
    top_k = int(payload.get("top_k") or request.args.get("top_k") or 20)
    top_k = max(1, min(50, top_k))
    template_style = str(payload.get("template") or request.args.get("template") or "IEEE").strip()
    draft_type = str(payload.get("draft_type") or request.args.get("draft_type") or "Article").strip()
    idea = str(payload.get("idea") or request.args.get("idea") or "").strip()

    result = _run_all_nine_modules(
        query=q,
        top_k=top_k,
        template_style=template_style,
        db_path=DB_PATH,
        draft_type=draft_type,
        idea_or_abstract=idea,
    )
    return jsonify(result)


if __name__ == "__main__":
    _ensure_ready()
    app.run(host="0.0.0.0", port=5000, debug=False)
