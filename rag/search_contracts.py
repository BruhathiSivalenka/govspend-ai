import pandas as pd
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

INDEX_PATH = "models/faiss_contracts.index"
METADATA_PATH = "models/contract_metadata.csv"

index = faiss.read_index(INDEX_PATH)
df = pd.read_csv(METADATA_PATH)

model = SentenceTransformer("all-MiniLM-L6-v2")

query = input("Ask a contract question: ")

query_embedding = model.encode([query])
query_embedding = np.array(query_embedding).astype("float32")

distances, indices = index.search(query_embedding, 5)

print("\nTop matching contracts:\n")

for rank, idx in enumerate(indices[0], start=1):
    row = df.iloc[idx]

    recipient = row["Recipient Name"]
    agency = row["Awarding Agency"]
    amount = row["Award Amount"]
    description = str(row["Description"])

    short_description = description[:500] + "..." if len(description) > 500 else description

    print("=" * 80)
    print(f"Result #{rank}")
    print(f"Recipient: {recipient}")
    print(f"Agency: {agency}")
    print(f"Award Amount: ${amount:,.2f}")
    print(f"Description: {short_description}")
    print(f"Similarity Distance: {distances[0][rank - 1]:.4f}")