import os
import pandas as pd
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# -------- CONFIG -------- #
DB_DIR = "./chrome_langchain_db"
CSV_PATH = "realistic_restaurant_reviews.csv"
COLLECTION_NAME = "restaurant_reviews"
MODEL_NAME = "mxbai-embed-large"

# -------- UTILS -------- #
def load_and_split_reviews(csv_path):
    df = pd.read_csv(csv_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20
    )

    all_chunks = []
    ids = []
    doc_id = 0

    for i, row in df.iterrows():
        full_text = f"{row['Title']} {row['Review']}"
        metadata = {"rating": row["Rating"], "date": row["Date"]}

        # Split text into chunks
        chunks = splitter.split_text(full_text)
        for chunk in chunks:
            all_chunks.append(Document(page_content=chunk, metadata=metadata, id=str(doc_id)))
            ids.append(str(doc_id))
            doc_id += 1

    return all_chunks, ids

def create_vector_store(db_path, collection_name, embeddings, documents=None, ids=None):
    vector_store = Chroma(
        collection_name=collection_name,
        persist_directory=db_path,
        embedding_function=embeddings
    )
    if documents and ids:
        vector_store.add_documents(documents=documents, ids=ids)
    return vector_store

# -------- MAIN -------- #
embeddings = OllamaEmbeddings(model=MODEL_NAME)
add_documents = not os.path.exists(DB_DIR)

documents, ids = ([], [])
if add_documents:
    documents, ids = load_and_split_reviews(CSV_PATH)

vector_store = create_vector_store(
    db_path=DB_DIR,
    collection_name=COLLECTION_NAME,
    embeddings=embeddings,
    documents=documents,
    ids=ids
)

retriever = vector_store.as_retriever(search_kwargs={"k": 5})
