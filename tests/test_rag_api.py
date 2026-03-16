"""
Happy-path tests for RAG API:
- /documents returns 200 with valid data
- /ask returns 200 with JSON { "answer": ..., "sources": [...] }
- /ask returns 400 when no documents have been loaded
"""
import pytest
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_rag_happy_path_and_errors():
    # 1. Ask without documents -> 400
    r_ask_before = client.post(
        "/ask",
        json={"question": "What is FastAPI?"},
    )
    assert r_ask_before.status_code == 400
    assert "detail" in r_ask_before.json()

    # 2. Ingest documents -> 200
    r_docs = client.post(
        "/documents",
        json={
            "documents": [
                "FastAPI is a modern web framework for building APIs with Python.",
                "LangChain is a framework for applications powered by language models.",
            ]
        },
    )
    assert r_docs.status_code == 200
    data_docs = r_docs.json()
    assert data_docs.get("message") == "Documents ingested successfully"

    # 3. Ask with documents loaded -> 200 and correct JSON structure (answer + sources)
    r_ask = client.post(
        "/ask",
        json={"question": "What is FastAPI?"},
    )
    assert r_ask.status_code == 200
    data_ask = r_ask.json()
    assert "answer" in data_ask
    assert "sources" in data_ask
    assert isinstance(data_ask["answer"], str)
    assert isinstance(data_ask["sources"], list)
