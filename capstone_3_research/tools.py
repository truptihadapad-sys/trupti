"""Capstone 3 (Research): Six sandboxed paper benchmark tools."""

from __future__ import annotations

import json
import math
from pathlib import Path
import chromadb

def safe_path(workdir: Path, filepath: str) -> Path:
    """Ensure file access remains inside the project workspace."""
    if not isinstance(filepath, str) or not filepath.strip():
        raise ValueError("Filepath must be a non-empty string.")

    root = workdir.resolve()
    target = (root / filepath).resolve()

    if target != root and root not in target.parents:
        raise PermissionError("Path escapes workspace.")

    return target


def valid_number(value):
    """Check whether a metric is a valid finite number."""

    if isinstance(value, bool) or value is None:
        return False

    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return False

    if not isinstance(value, (int, float)):
        return False

    return math.isfinite(float(value))



def list_dir(workdir: Path, directory: str = ".") -> dict:
    try:
        target = safe_path(workdir, directory)
        if not target.is_dir():
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing directory '{directory}'."}
        return {"ok": True, "entries": sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def read_papers(workdir: Path, filepath: str) -> dict:
    try:
        target = safe_path(workdir, filepath)
        if not target.is_file():
            data_dir = workdir / "data"
            hints = sorted(f"data/{p.name}" for p in data_dir.iterdir()) if data_dir.is_dir() else []
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing '{filepath}'.", "hints": hints}
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected JSON array of paper abstracts."}
        valid, quarantined = [], []
        for idx, row in enumerate(raw):
            if not isinstance(row, dict) or "paper_id" not in row:
                quarantined.append({"index": idx, "reason": "malformed_row"})
                continue
            vals = [row.get("latency_ms", 0), row.get("f1_score", 0)]
            if any(not isinstance(v, (int, float)) or math.isnan(float(v)) for v in vals):
                quarantined.append({"index": idx, "paper_id": row.get("paper_id"), "reason": "NaN_or_non_numeric"})
                continue
            valid.append(row)
        return {"ok": True, "filepath": filepath, "records": valid, "quarantined": quarantined}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def query_standards(workdir: Path, query_text: str) -> dict:
    try:
        client = chromadb.PersistentClient(path=str(workdir / "capstone_memory"))
        col = client.get_or_create_collection("research_specs")
        if col.count() == 0:
            return {"ok": True, "hits": []}
        res = col.query(query_texts=[query_text], n_results=min(2, col.count()), include=["documents", "distances"])
        return {"ok": True, "hits": [{"text": d, "distance": round(float(dist), 4)} for d, dist in zip(res["documents"][0], res["distances"][0])]}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def write_report(workdir: Path, filepath: str, content: str) -> dict:
    try:
        if not isinstance(content, str):
            raise ValueError("Report content must be a string.")
        target = safe_path(workdir, filepath)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "filepath": filepath, "bytes_written": len(content.encode("utf-8"))}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}

def find_pareto_frontier(workdir: Path, records: list) -> dict:
    """
    Find non-dominated papers by minimizing latency
    and maximizing F1 score.
    """

    try:
        valid_records = []

        # Step 1: Validate paper metrics
        for paper in records:

            if not isinstance(paper, dict):
                continue

            latency = paper.get("latency_ms")
            f1 = paper.get("f1_score")

            if not valid_number(latency) or not valid_number(f1):
                continue

            latency = float(latency)
            f1 = float(f1)

            if latency < 0 or not 0 <= f1 <= 1:
                continue

            valid_records.append((paper, latency, f1))

        # Step 2: Find non-dominated papers
        frontier = []

        for current, current_latency, current_f1 in valid_records:

            dominated = False

            for other, other_latency, other_f1 in valid_records:

                if other is current:
                    continue

                if (
                    other_latency <= current_latency
                    and other_f1 >= current_f1
                    and (
                        other_latency < current_latency
                        or other_f1 > current_f1
                    )
                ):
                    dominated = True
                    break

            if not dominated:
                frontier.append(current)

        return {
            "ok": True,
            "frontier": frontier,
            "count": len(frontier),
            "rejected_invalid": len(records) - len(valid_records)
        }

    except Exception as exc:
        return {
            "ok": False,
            "error": type(exc).__name__,
            "detail": str(exc)
        }

def export_bibtex_summary(
    workdir: Path,
    qualified_records: list,
    filepath: str
) -> dict:
    """
    Export qualified research papers as BibTeX entries.
    Files are restricted to the project's out/ directory.
    """

    try:
        root = workdir.resolve()
        output_dir = (root / "out").resolve()

        target = (root / filepath).resolve()

        # Ensure output directory is inside workspace
        if root not in output_dir.parents:
            raise PermissionError("Invalid output directory.")

        # Allow files only inside out/
        if output_dir not in target.parents:
            raise PermissionError(
                "BibTeX files must be saved inside out/."
            )

        if not isinstance(qualified_records, list):
            raise ValueError("Expected a list of research papers.")

        entries = []

        def escape_bibtex(value):
            return (
                str(value)
                .replace("\\", "\\textbackslash{}")
                .replace("{", "\\{")
                .replace("}", "\\}")
            )

        for index, paper in enumerate(qualified_records):

            if not isinstance(paper, dict):
                continue

            paper_id = paper.get("paper_id")

            if not paper_id:
                continue

            title = escape_bibtex(
                paper.get("title", "Untitled Research Paper")
            )

            authors = escape_bibtex(
                paper.get("authors", "Unknown Author")
            )

            year = paper.get("year", "2025")

            if (
                isinstance(year, bool)
                or not str(year).isdigit()
                or len(str(year)) != 4
            ):
                year = "2025"

            key = "".join(
                ch if ch.isalnum() else "_"
                for ch in str(paper_id)
            )

            entry = f"""@article{{{key},
  title = {{{title}}},
  author = {{{authors}}},
  year = {{{year}}}
}}"""

            entries.append(entry)

        output_dir.mkdir(parents=True, exist_ok=True)

        target.parent.mkdir(parents=True, exist_ok=True)

        target.write_text(
            "\n\n".join(entries),
            encoding="utf-8"
        )

        return {
            "ok": True,
            "filepath": str(target.relative_to(root)),
            "papers_exported": len(entries)
        }

    except Exception as exc:
        return {
            "ok": False,
            "error": type(exc).__name__,
            "detail": str(exc)
        }

TOOL_REGISTRY = {
    "list_dir": list_dir,
    "read_papers": read_papers,
    "query_standards": query_standards,
    "write_report": write_report,
    "find_pareto_frontier": find_pareto_frontier,
    "export_bibtex_summary": export_bibtex_summary,
}
