"""Tests for passage chunking, typo correction, and extractive answers."""

from agents.analyst.extractive import extract_answer
from agents.researcher.researcher import research
from agents.workflows.graph import execute_task
from tools.search.bm25 import correct_terms, tokenize
from tools.search.passages import chunk_markdown, chunk_python
from tools.search.workspace_search import search_workspace

GUIDE = """# Guide

## LoRA

Full fine-tuning updates every weight. LoRA freezes the base weights and
trains two small low-rank matrices instead.

| Option | Meaning |
|---|---|
| `rank` | Size of the low-rank matrices that LoRA learns for each layer |

```powershell
python -m scripts.finetune_llm
```

## Unrelated

Bananas are yellow and grow in bunches on tall plants.
"""


def test_markdown_passages_follow_sections_with_line_ranges() -> None:
    passages = chunk_markdown("docs/GUIDE.md", GUIDE)

    titles = [passage.title for passage in passages]
    assert titles == ["Guide > LoRA", "Guide > Unrelated"]
    assert passages[0].start_line == 5
    assert "low-rank matrices" in passages[0].text


def test_python_passages_split_functions_and_classes() -> None:
    source = '"""Module doc."""\n\nclass Cache:\n    """Stores keys."""\n\n    def reset(self):\n        return None\n\n\ndef helper():\n    return 1\n'

    titles = [passage.title for passage in chunk_python("m.py", source)]

    assert titles == ["m.py (module)", "class Cache", "def Cache.reset()", "def helper()"]


def test_tokenizer_splits_camel_case_and_snake_case() -> None:
    assert set(tokenize("kv cache")) <= set(tokenize("KVCache"))
    assert set(tokenize("stream generate")) <= set(tokenize("stream_generate"))


def test_stemming_matches_word_variants() -> None:
    assert tokenize("resumed") == tokenize("resume") == tokenize("resuming")
    assert tokenize("tokens") == tokenize("token")


def test_typo_correction_prefers_common_spelling() -> None:
    frequency = {"lora": 12, "llora": 1, "tokenizer": 9}
    assert correct_terms(["llora", "tokenzier", "banana"], frequency) == [
        "lora",
        "tokenizer",
        "banana",
    ]


def test_search_returns_passages_and_corrects_typos(tmp_path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "GUIDE.md").write_text(GUIDE * 3, encoding="utf-8")

    results = search_workspace(tmp_path, "How does LLORA work?", max_results=2)

    assert results[0]["title"] == "Guide > LoRA"
    assert "lora" in str(results[0]["query_terms"]).split()
    assert results[0]["end_line"] >= results[0]["line"]


def test_extractive_answer_quotes_prose_with_citations(tmp_path) -> None:
    (tmp_path / "GUIDE.md").write_text(GUIDE, encoding="utf-8")

    answer = extract_answer(research(tmp_path, "explain lora rank"))

    assert answer
    assert all("[`GUIDE.md:" in sentence for sentence in answer)
    joined = " ".join(answer)
    assert "LoRA freezes the base weights" in joined
    assert "python -m" not in joined  # commands are not prose
    assert "Bananas" not in joined


def test_agent_report_contains_answer_and_key_passages(tmp_path) -> None:
    (tmp_path / "GUIDE.md").write_text(GUIDE, encoding="utf-8")

    result = execute_task(
        "How does LoRA work?", workspace=tmp_path, history_path=tmp_path / "h.sqlite3"
    )

    report = result["final_response"]
    assert "## Answer" in report and "## Key passages" in report
    assert result["review"].passed


def test_agent_reports_no_evidence_for_off_topic_questions(tmp_path) -> None:
    (tmp_path / "GUIDE.md").write_text(GUIDE, encoding="utf-8")

    result = execute_task(
        "tell me about cristiano ronaldo", workspace=tmp_path,
        history_path=tmp_path / "h.sqlite3",
    )

    assert "No matching workspace evidence" in result["final_response"]
    assert "Model chat" in result["final_response"]
