import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

INPUT_PATH = "data/clean_contracts.csv"
INDEX_PATH = "models/faiss_contracts.index"
METADATA_PATH = "models/contract_metadata.csv"

df = pd.read_csv(INPUT_PATH)

print("Rows loaded:", len(df))

texts = df["contract_text"].astype(str).tolist()

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Creating embeddings...")
embeddings = model.encode(texts, show_progress_bar=True)

embeddings = np.array(embeddings).astype("float32")

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

faiss.write_index(index, INDEX_PATH)

df.to_csv(METADATA_PATH, index=False)

print("Embeddings shape:", embeddings.shape)
print("Saved FAISS index:", INDEX_PATH)
print("Saved metadata:", METADATA_PATH)