import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.embeddings import HashingEmbedder  # noqa: E402
from app.llm import ExtractiveLLM  # noqa: E402
from app.pipeline import RAGPipeline  # noqa: E402


@pytest.fixture()
def pipeline() -> RAGPipeline:
    p = RAGPipeline(HashingEmbedder(), ExtractiveLLM(), Settings(seed_docs_dir=None))
    p.ingest_directory(ROOT / "data" / "docs")
    return p
