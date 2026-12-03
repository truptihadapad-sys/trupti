"""Capstone 3 (Research): Functional, security, and memory tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from capstone_3_research.agent import run_agent
from capstone_3_research.tools import (
    read_papers,
    list_dir,
    write_report,
    find_pareto_frontier,
    export_bibtex_summary,
)


def test_research_synthesis_self_heal_and_recall(tmp_path: Path):
    shutil.copytree(
        Path(__file__).resolve().parent / "data",
        tmp_path / "data"
    )

    goal = "Synthesize edge ECE literature benchmarks and flag production studies."

    r1 = run_agent(goal, workdir=tmp_path, mock_llm=True)

    trace1 = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]

    assert any(row["status"] == "error" for row in trace1)
    assert any(row["status"] == "recovered" for row in trace1)
    assert (tmp_path / "out" / "research_report.md").exists()

    r2 = run_agent(goal, workdir=tmp_path, mock_llm=True)

    assert r2["recalled"] >= 1
    assert r2["steps"] < r1["steps"]

    (tmp_path / "data" / "nan_paper.json").write_text(
        '[{"paper_id": "P1", "latency_ms": null, "f1_score": 0.9}]',
        encoding="utf-8"
    )

    res = read_papers(tmp_path, "data/nan_paper.json")

    assert res["ok"] is True
    assert len(res["quarantined"]) == 1


def test_read_papers_rejects_invalid_metrics(tmp_path: Path):
    data = [
        {"paper_id": "P1", "latency_ms": None, "f1_score": 0.9},
        {"paper_id": "P2", "latency_ms": "NaN", "f1_score": 0.9},
        {"paper_id": "P3", "latency_ms": 10, "f1_score": "NaN"},
        {"paper_id": "P4", "latency_ms": 10, "f1_score": 0.9},
    ]

    (tmp_path / "papers.json").write_text(
        json.dumps(data),
        encoding="utf-8"
    )

    result = read_papers(tmp_path, "papers.json")

    assert result["ok"] is True
    assert len(result["records"]) == 1
    assert len(result["quarantined"]) == 3


@pytest.mark.parametrize("content", ["null", '{"paper_id": "P1"}', '"text"'])
def test_read_papers_rejects_wrong_root_type(tmp_path: Path, content: str):
    (tmp_path / "wrong.json").write_text(content, encoding="utf-8")

    result = read_papers(tmp_path, "wrong.json")

    assert result["ok"] is False
    assert result["error"] == "SchemaError"


def test_read_papers_rejects_unsafe_path(tmp_path: Path):
    result = read_papers(tmp_path, "../../outside.json")

    assert result["ok"] is False
    assert result["error"] == "PermissionError"


def test_list_dir_rejects_unsafe_path_and_null(tmp_path: Path):
    unsafe = list_dir(tmp_path, "../../")

    assert unsafe["ok"] is False
    assert unsafe["error"] == "PermissionError"

    null_result = list_dir(tmp_path, None)

    assert null_result["ok"] is False


def test_write_report_rejects_unsafe_path_and_null(tmp_path: Path):
    unsafe = write_report(
        tmp_path,
        "../../outside.txt",
        "This should not be written."
    )

    assert unsafe["ok"] is False
    assert unsafe["error"] == "PermissionError"

    null_result = write_report(
        tmp_path,
        None,
        "Test content"
    )

    assert null_result["ok"] is False

    null_content = write_report(
        tmp_path,
        "out/null.txt",
        None
    )

    assert null_content["ok"] is False


def test_find_pareto_frontier(tmp_path: Path):
    records = [
        {"paper_id": "A", "latency_ms": 10, "f1_score": 0.90},
        {"paper_id": "B", "latency_ms": 12, "f1_score": 0.95},
        {"paper_id": "C", "latency_ms": 15, "f1_score": 0.80},
        {"paper_id": "D", "latency_ms": None, "f1_score": 0.99},
    ]

    result = find_pareto_frontier(tmp_path, records)

    assert result["ok"] is True

    frontier_ids = {
        paper["paper_id"] for paper in result["frontier"]
    }

    assert frontier_ids == {"A", "B"}
    assert result["rejected_invalid"] == 1


def test_export_bibtex_summary(tmp_path: Path):
    papers = [
        {
            "paper_id": "ECE-2025-101",
            "title": "Edge AI Research",
            "authors": "Demo Author",
            "year": 2025,
        }
    ]

    result = export_bibtex_summary(
        tmp_path,
        papers,
        "out/test_summary.bib"
    )

    assert result["ok"] is True
    assert result["papers_exported"] == 1

    bib_file = tmp_path / "out" / "test_summary.bib"

    assert bib_file.exists()
    assert "@article" in bib_file.read_text(encoding="utf-8")


def test_export_bibtex_rejects_unsafe_path(tmp_path: Path):
    result = export_bibtex_summary(
        tmp_path,
        [],
        "../outside.bib"
    )

    assert result["ok"] is False
    assert result["error"] == "PermissionError"