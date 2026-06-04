import weaviate
from ingest_data import calculate_embedding

COLLECTION_NAME = "knowledge_base"

# CLEANING
def clean(text: str) -> str:
    return (
        text.replace("\n\n", "\n")
            .strip()
    )


def is_valid(text: str) -> bool:
    """
    filtruje śmieci z RAG (UI dumpy, questy, ucięte dane)
    """
    if not text:
        return False

    if len(text) < 80:
        return False

    bad_signals = [
        "FOUND:",
        "Meta",
        "Akt:",
        "Opis",
        "Główna informacja"
    ]

    return not any(b in text[:200] for b in bad_signals)

# SEARCH
def search_similar(query, top_k=3):
    db_client = weaviate.connect_to_local(
        host="localhost",
        port=8080,
        grpc_port=50051
    )

    try:
        collection = db_client.collections.get(COLLECTION_NAME)

        query_embedding = calculate_embedding(query)

        results = collection.query.near_vector(
            near_vector=query_embedding,
            limit=top_k
        )

        docs = [
            obj.properties.get("text", "")
            for obj in results.objects
        ]

        for obj in results.objects:
            text = obj.properties.get("text", "")

            score = getattr(obj.metadata, "score", None)

            if score is None:
                docs.append(text)
                continue

            if score > 0.75:
                docs.append(text)

            print("\n--- DOC ---")
            print(text[:300])

        return docs

    except Exception as e:
        print(f"Błąd RAG: {e}")
        return []

    finally:
        db_client.close()