"""Optional local BGE-M3 encoder for dense retrieval."""

from functools import lru_cache


@lru_cache(maxsize=1)
def load_BGEM3_model():
    from FlagEmbedding import BGEM3FlagModel

    return BGEM3FlagModel("BAAI/bge-m3", use_fp16=True, device="cuda:0")


def get_embeddings(documents):
    return load_BGEM3_model().encode(documents, batch_size=64, max_length=2560)["dense_vecs"]
