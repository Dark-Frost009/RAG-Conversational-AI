import os

# transformers reads USE_TF once, on first import, and some langchain test helpers
# import it before rag_retrieval can set this (see rag_retrieval/__init__.py).
os.environ.setdefault("USE_TF", "0")
