import hashlib
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import time
from typing import Any
import urllib.parse
import urllib.request


DB_PATH = Path("out/research_studio.db")
UPLOAD_DIR = Path("out/uploaded_papers")


def _decode_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    pos_map: dict[int, str] = {}
    for word, positions in inverted_index.items():
        if isinstance(positions, list):
            for pos in positions:
                if isinstance(pos, int):
                    pos_map[pos] = word
    if not pos_map:
        return ""
    return " ".join(pos_map[idx] for idx in sorted(pos_map.keys()))


def _detect_source_group(venue: str, institutions: list[str], fallback: str = "IEEE") -> str:
    combined = f"{venue} {' '.join(institutions)}".lower()
    if "azad" in combined or "islamic azad" in combined:
        return "Islamic Azad University"
    if "ieee" in combined or "institute of electrical and electronics engineers" in combined:
        return "IEEE"
    if "springer" in combined:
        return "Springer"
    if "elsevier" in combined or "sciencedirect" in combined:
        return "Elsevier"
    return fallback


def _extract_links(work: dict[str, Any]) -> tuple[str, str]:
    oa = work.get("open_access") or {}
    primary = work.get("primary_location") or {}
    best_oa = work.get("best_oa_location") or {}

    pdf_url = ""
    for cand in [
        best_oa.get("pdf_url") if isinstance(best_oa, dict) else "",
        primary.get("pdf_url") if isinstance(primary, dict) else "",
        oa.get("oa_url") if isinstance(oa, dict) else "",
    ]:
        if cand and str(cand).strip():
            pdf_url = str(cand).strip()
            break

    landing_url = ""
    for cand in [
        primary.get("landing_page_url") if isinstance(primary, dict) else "",
        best_oa.get("landing_page_url") if isinstance(best_oa, dict) else "",
        work.get("doi") or "",
        work.get("id") or "",
    ]:
        if cand and str(cand).strip():
            landing_url = str(cand).strip()
            break

    open_url = pdf_url or landing_url
    return open_url, pdf_url


def fetch_openalex_works(
    query: str,
    per_page: int = 50,
    page: int = 1,
    require_azad_affiliation: bool = False,
) -> list[dict[str, Any]]:
    encoded_q = urllib.parse.quote(query)
    url = (
        f"https://api.openalex.org/works?search={encoded_q}"
        f"&per-page={per_page}&page={page}&mailto=research.studio@example.org"
    )
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ResearchStudio/1.0 (mailto:research.studio@example.org)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return []

    results = payload.get("results") or []
    records: list[dict[str, Any]] = []

    for w in results:
        if not isinstance(w, dict):
            continue
        title = str(w.get("display_name") or w.get("title") or "").strip()
        if not title:
            continue

        raw_id = str(w.get("id") or "").split("/")[-1].strip()
        if not raw_id:
            continue

        authorships = w.get("authorships") or []
        author_names: list[str] = []
        inst_names: list[str] = []
        for a in authorships:
            if not isinstance(a, dict):
                continue
            author_obj = a.get("author") or {}
            if isinstance(author_obj, dict) and author_obj.get("display_name"):
                author_names.append(str(author_obj["display_name"]).strip())
            for inst in a.get("institutions") or []:
                if isinstance(inst, dict) and inst.get("display_name"):
                    inst_names.append(str(inst["display_name"]).strip())

        primary = w.get("primary_location") or {}
        source_obj = primary.get("source") if isinstance(primary, dict) else {}
        venue = str((source_obj or {}).get("display_name") or "").strip()
        if not venue and inst_names:
            venue = inst_names[0]
        if not venue:
            venue = "Academic Publication"

        combined_meta = f"{venue} {' '.join(inst_names)} {title}".lower()
        if require_azad_affiliation and "azad" not in combined_meta:
            continue

        if not author_names:
            continue
        authors_str = ", ".join(author_names[:5])
        year = int(w.get("publication_year") or 2023)

        concepts = w.get("concepts") or []
        concept_names = [
            str(c.get("display_name")).strip()
            for c in concepts
            if isinstance(c, dict) and c.get("display_name")
        ]
        domain = concept_names[0] if concept_names else "Computer Science & Engineering"
        method = concept_names[1] if len(concept_names) > 1 else domain
        dataset = "OpenAlex Real Publication"

        abstract = _decode_abstract(w.get("abstract_inverted_index")).strip()
        if not abstract:
            abstract = f"Published work '{title}' by {authors_str} ({year}) in {venue}."

        source_group = _detect_source_group(venue=venue, institutions=inst_names, fallback="IEEE")
        paper_url, pdf_url = _extract_links(w)
        if not paper_url:
            continue

        doc_kind = "Proposal" if "proposal" in title.lower() else "Article"

        records.append(
            {
                "id": raw_id,
                "doc_type": doc_kind,
                "title": title,
                "authors": authors_str,
                "year": year,
                "domain": domain,
                "method": method,
                "dataset": dataset,
                "venue": venue,
                "source_group": source_group,
                "url": paper_url,
                "pdf_url": pdf_url,
                "abstract": abstract,
                "citations": json.dumps(w.get("referenced_works") or []),
            }
        )
    return records


def init_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    existing = cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='papers'"
    ).fetchone()
    if existing:
        cols = [r[1] for r in cur.execute("PRAGMA table_info(papers)").fetchall()]
        if "doc_type" not in cols or "pdf_url" not in cols:
            cur.execute("DROP TABLE papers")

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS papers (
            id TEXT PRIMARY KEY,
            doc_type TEXT,
            title TEXT,
            authors TEXT,
            year INTEGER,
            domain TEXT,
            method TEXT,
            dataset TEXT,
            venue TEXT,
            source_group TEXT,
            url TEXT,
            pdf_url TEXT,
            abstract TEXT,
            citations TEXT
        )
        """
    )
    conn.commit()
    return conn


def upsert_papers(records: list[dict[str, Any]], db_path: Path = DB_PATH) -> int:
    if not records:
        return 0
    conn = init_db(db_path)
    cur = conn.cursor()
    rows = [
        (
            r["id"],
            r.get("doc_type", "Article"),
            r["title"],
            r["authors"],
            r["year"],
            r["domain"],
            r["method"],
            r["dataset"],
            r["venue"],
            r["source_group"],
            r.get("url", ""),
            r.get("pdf_url", ""),
            r["abstract"],
            r.get("citations", "[]"),
        )
        for r in records
    ]
    cur.executemany(
        "INSERT OR REPLACE INTO papers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    total = cur.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    conn.close()
    return total


def _extract_uploaded_text(file_bytes: bytes, filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        try:
            import pypdf  # type: ignore

            reader = pypdf.PdfReader(BytesIO(file_bytes))
            pages_txt = [p.extract_text() or "" for p in reader.pages[:25]]
            joined = " ".join(" ".join(pages_txt).split())
            if joined:
                return joined[:8000]
        except Exception:
            pass
        try:
            import fitz  # type: ignore

            doc = fitz.open(stream=file_bytes, filetype="pdf")
            pages_txt = [p.get_text() or "" for p in doc[:25]]
            doc.close()
            joined = " ".join(" ".join(pages_txt).split())
            if joined:
                return joined[:8000]
        except Exception:
            pass

    decoded = file_bytes.decode("utf-8", errors="ignore")
    cleaned = " ".join(decoded.split())
    return cleaned[:8000] if cleaned else f"Uploaded file content from {filename}."


def save_uploaded_paper(
    file_bytes: bytes,
    filename: str,
    doc_type_input: str = "Article",
    title_input: str = "",
    authors_input: str = "",
    year_input: int = 2026,
    source_group_input: str = "Islamic Azad University",
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    stored_path = UPLOAD_DIR / safe_name
    stored_path.write_bytes(file_bytes)

    digest = hashlib.sha256(file_bytes).hexdigest()[:10].upper()
    paper_id = f"UPL-{digest}"
    extracted_text = _extract_uploaded_text(file_bytes, safe_name)

    clean_title = title_input.strip() or Path(safe_name).stem.replace("_", " ").replace("-", " ").strip()
    clean_authors = authors_input.strip() or "Uploaded Researcher"
    file_uri = stored_path.resolve().as_uri()

    record = {
        "id": paper_id,
        "doc_type": doc_type_input,
        "title": clean_title,
        "authors": clean_authors,
        "year": int(year_input),
        "domain": "Uploaded Research Document",
        "method": "Uploaded Text / PDF Analysis",
        "dataset": safe_name,
        "venue": f"{source_group_input} ({safe_name})",
        "source_group": source_group_input.strip() or "Uploaded Paper",
        "url": file_uri,
        "pdf_url": file_uri,
        "abstract": extracted_text,
        "citations": "[]",
    }
    upsert_papers([record], db_path=db_path)
    return record


def seed_initial_real_corpus(db_path: Path = DB_PATH, max_records: int = 1000) -> int:
    conn = init_db(db_path)
    cur = conn.cursor()
    cur.execute("DELETE FROM papers WHERE id NOT LIKE 'UPL-%'")
    conn.commit()
    conn.close()

    queries = [
        ("Islamic Azad University", 3, True),
        ("Islamic Azad University engineering signal machine learning", 2, True),
        ("EEG emotion recognition transformer", 3, False),
        ("brain computer interface deep learning", 2, False),
        ("IEEE signal processing neural network", 3, False),
        ("Springer knowledge graph artificial intelligence", 3, False),
        ("Elsevier systematic literature review transformer", 3, False),
        ("medical image domain adaptation vision transformer", 2, False),
        ("federated learning physiological signal", 2, False),
        ("embedded microcontroller real time control", 2, False),
        ("research proposal methodology framework", 2, False),
    ]

    total = 0
    for q, pages, azad_only in queries:
        for page in range(1, pages + 1):
            if total >= max_records:
                return total
            recs = fetch_openalex_works(query=q, per_page=50, page=page, require_azad_affiliation=azad_only)
            remaining = max(0, max_records - total)
            total = upsert_papers(recs[:remaining], db_path=db_path)
            print(f"[REAL] '{q}' p.{page} -> +{len(recs[:remaining])} real papers | DB total: {total}")
            time.sleep(0.15)
            if total >= max_records:
                break

    print(f"[OK] Finished collecting {total} real papers with real authors.")
    return total


if __name__ == "__main__":
    seed_initial_real_corpus(DB_PATH, max_records=1000)
