import re
from openai import OpenAI
from pathlib import Path
import weaviate
import weaviate.classes.config as wc
from weaviate.collections.classes.config import (
    Configure,
    VectorDistances
)

COLLECTION_NAME = "knowledge_base"

# EMBEDDING CLIENT
embedding_client = OpenAI(
    base_url="http://localhost:8085/v1",
    api_key="dummy"
)


def calculate_embedding(text: str):

    response = embedding_client.embeddings.create(
        model="BAAI/bge-m3",
        input=text
    )

    return response.data[0].embedding


# LOAD FILES
def load_data(data_path="./achi"):

    texts = []

    path = Path(data_path)

    if not path.exists():
        print(f"Folder {data_path} nie istnieje")
        return texts

    for extension in ["*.md"]:

        for file in path.glob(extension):

            content = file.read_text(
                encoding="utf-8"
            )

            texts.append(content)

    return texts


# CHUNKING
def chunk_text(text, chunk_size=800, overlap=200):
    sentences = re.split(r'#', text)

    chunks = []
    current = ""

    for s in sentences:
        if len(current) + len(s) > chunk_size:
            chunks.append(current)
            current = current[-overlap:]
        current += " " + s

    if current.strip():
        chunks.append(current)

    return chunks

def is_real_fact(text):
    return (
        "Opis" not in text[:100] and
        "Meta" not in text[:100] and
        "Główna informacja" not in text[:100] and
        len(text.strip()) > 120
    )

# INGEST
def ingest():

    texts = load_data()

    if not texts:
        print("Brak plików .md")
        return

    chunks = []

    for text in texts:
        raw_chunks = chunk_text(text)

        filtered_chunks = [
            c for c in raw_chunks if is_real_fact(c)
        ]

        chunks.extend(filtered_chunks)

    print(
        f"Tworzenie embeddingów "
        f"dla {len(chunks)} chunków"
    )

    db_client = weaviate.connect_to_local(
        host="localhost",
        port=8080,
        grpc_port=50051
    )

    try:

        print("Połączono z Weaviate")

        if db_client.collections.exists(
            COLLECTION_NAME
        ):
            print("Usuwam starą kolekcję...")
            db_client.collections.delete(
                COLLECTION_NAME
            )

        print("Tworzę kolekcję...")

        db_client.collections.create(
            name=COLLECTION_NAME,

            properties=[
                wc.Property(
                    name="text",
                    data_type=wc.DataType.TEXT
                )
            ],

            vector_config=(
                Configure.Vectors.self_provided(
                    vector_index_config=(
                        Configure.VectorIndex.hnsw(
                            distance_metric=(
                                VectorDistances.COSINE
                            )
                        )
                    )
                )
            )
        )

        collection = (
            db_client.collections.get(
                COLLECTION_NAME
            )
        )

        with collection.batch.dynamic() as batch:

            for idx, chunk in enumerate(chunks):

                print(
                    f"Embedding "
                    f"{idx + 1}/{len(chunks)}"
                )

                embedding = (
                    calculate_embedding(chunk)
                )

                batch.add_object(
                    properties={
                        "text": chunk
                    },
                    vector=embedding
                )

        total = (
            collection.aggregate
            .over_all(
                total_count=True
            )
            .total_count
        )

        print(
            f"Dodano "
            f"{total} chunków"
        )

    except Exception as e:
        print(f"Błąd: {e}")

    finally:
        db_client.close()


if __name__ == "__main__":
    ingest()