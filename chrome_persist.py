import chromadb

from chromadb.utils import embedding_functions

default_ef = embedding_functions.DefaultEmbeddingFunction()
chroma_client = chromadb.PersistentClient(path="./db/chroma_persist")

collection = chroma_client.create_collection("my_collection", embedding_function=default_ef)

# Creating Dummy Data
documents = [
    {"id":"doc1", "text": "Hello, world!"},
    {"id":"doc2", "text": "How are you today?"},
    {"id":"doc3", "text": "China is second largest economy in the world."}
]

for doc in documents:
    collection.upsert(ids=doc["id"], documents=doc["text"])

query_text = "Niharika got her books"

results = collection.query(
    query_texts=[query_text],
    n_results=3,
)

for idx, document in enumerate(results["documents"][0]):
    doc_id = results["ids"][0][idx]
    distance = results["distances"][0][idx]
    print(
        f"For the query: {query_text}, \n Found similar document: {document} (ID: {doc_id}, distance: {distance})"
    )