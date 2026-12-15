from functools import lru_cache

from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def load_embedding_model(model_name: str):
    """Load and cache the embedding model."""
    return SentenceTransformer(
        model_name,
        device="cpu"
    )


class LocalEmbeddings(Embeddings):
    """Generate normalized embeddings locally."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 16
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.model = load_embedding_model(model_name)

    def embed_documents(
        self,
        texts: list[str]
    ) -> list[list[float]]:

        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True
        )

        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:

        if not text.strip():
            raise ValueError("Query cannot be empty.")

        return self.embed_documents([text])[0]

    @property
    def dimension(self) -> int:
        return self.model.get_embedding_dimension()


if __name__ == "__main__":

    import numpy as np

    embeddings = LocalEmbeddings()

    documents = [
        "The company's net income increased by 25 percent.",
        "The company opened five new offices.",
        "The organization hired 500 employees."
    ]

    query = "How much did the company's profit grow?"

    document_vectors = np.array(
        embeddings.embed_documents(documents)
    )

    query_vector = np.array(
        embeddings.embed_query(query)
    )

    scores = document_vectors @ query_vector

    print("Embedding dimension:", embeddings.dimension)
    print("Document vector shape:", document_vectors.shape)

    print("\nSimilarity scores:")

    for index in np.argsort(scores)[::-1]:
        print(f"{scores[index]:.4f} | {documents[index]}")

    print("\nLocal embedding test completed.")