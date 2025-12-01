import os
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import faiss

d = 4      # dimension
nb = 1000  # database size
nq = 5     # queries
np.random.seed(0)

xb = np.random.random((nb, d)).astype("float32")
xq = np.random.random((nq, d)).astype("float32")

index = faiss.IndexFlatL2(d)
index.add(xb)
D, I = index.search(xq, 3)

print("Index ntotal:", index.ntotal)
print("Distances:", D)
print("Indices:", I)
