import pytest

from docagent import config
from docagent.chunking import chunk_documents
from docagent.documents import load_documents
from docagent.tools import Toolbox
from docagent.vector_store import VectorStore


@pytest.fixture(scope="session")
def documents():
    return load_documents(config.DOCUMENTS_DIR)


@pytest.fixture(scope="session")
def store(documents):
    return VectorStore.build(chunk_documents(documents))


@pytest.fixture(scope="session")
def toolbox(store, documents):
    return Toolbox(store, documents)
