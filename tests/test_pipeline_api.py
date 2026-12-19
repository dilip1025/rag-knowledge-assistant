import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.api import create_app
from app.integrations.langchain_retriever import HybridLangChainRetriever
from scripts.evaluate import evaluate

ROOT = Path(__file__).resolve().parents[1]


def test_query_returns_grounded_answer_with_citations(pipeline):
    ans = pipeline.query("How long is a password reset link valid?")
    assert "30 minutes" in ans.answer
    assert ans.citations and ans.citations[0].doc_id == "account-security"
    assert "[1]" in ans.answer
    assert set(ans.stages_ms) == {"retrieve", "pack", "generate"}


def test_repeat_query_is_served_from_cache(pipeline):
    first = pipeline.query("What is the API rate limit?")
    second = pipeline.query("what is the API rate limit?")
    assert not first.cached and second.cached
    assert second.answer == first.answer


def test_ingest_invalidates_cache_and_delete_removes_doc(pipeline):
    pipeline.query("Who is the mascot?")
    pipeline.ingest("Our mascot is a red panda called Momo.", "Brand", doc_id="brand")
    ans = pipeline.query("Who is the mascot?")
    assert not ans.cached and "Momo" in ans.answer
    assert pipeline.delete("brand") and "brand" not in pipeline.documents


def test_retrieval_quality_floor_on_eval_set(pipeline):
    # Regression guard: fails if a change makes retrieval noticeably worse.
    lines = (ROOT / "data/eval/qa.jsonl").read_text().splitlines()
    qa = [json.loads(line) for line in lines if line.strip()]
    for mode in ("bm25", "dense", "hybrid"):
        result = evaluate(pipeline, qa, mode, 3)
        assert result["hit@3"] >= 0.8, result


def test_langchain_retriever_adapter(pipeline):
    docs = HybridLangChainRetriever(pipeline=pipeline, k=2).invoke("webhook signature")
    assert len(docs) == 2 and docs[0].metadata["doc_id"] == "api-and-integrations"


def test_api_endpoints(pipeline):
    with TestClient(create_app(pipeline)) as client:
        assert client.get("/health").json()["status"] == "ok"
        r = client.post("/documents", json={"documents": [{"title": "Office", "text": "The office is in Bengaluru.", "doc_id": "office"}]})
        assert r.status_code == 201
        q = client.post("/query", json={"question": "Where is the office?", "top_k": 2})
        assert q.status_code == 200
        body = q.json()
        assert "Bengaluru" in body["answer"] and body["citations"][0]["doc_id"] == "office"
        assert "X-Process-Time-Ms" in q.headers
        assert client.delete("/documents/office").status_code == 200
        assert client.delete("/documents/office").status_code == 404
        assert client.post("/query", json={"question": "x"}).status_code == 422
        assert client.get("/stats").json()["documents"] == 6
