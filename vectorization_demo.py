import os
os.environ['HF_TOKEN'] = 'your hf_token here' # type: ignore

from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

categories = ['rec.sport.baseball', 'sci.space']
data = fetch_20newsgroups(categories=categories, shuffle=True, random_state=42)
texts = data.data[:100] # type: ignore
labels = data.target[:100] # type: ignore

print(f"Loaded {len(texts)} documents")

# Vectorize the text using TF-IDF
tfidf = TfidfVectorizer(max_features=100, stop_words='english')
x_tfidf = tfidf.fit_transform(texts)

# Reduce to 2D using PCA
pca = PCA(n_components=2)
x_2d = pca.fit_transform(x_tfidf.toarray()) # type: ignore
print("TF-IDF + PCA completed")

# Vectorize the text using Sentence Transformers
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')

x_emb = model.encode(texts, show_progress_bar=True)

# Reduce and plot
x_2d_emb = PCA(n_components=2).fit_transform(x_emb)

# Plotting
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
ax1.scatter(x_2d[:, 0], x_2d[:, 1], c=labels, cmap='viridis', alpha=0.7)
ax1.set_title('TF-IDF + PCA')
ax2.scatter(x_2d_emb[:, 0], x_2d_emb[:, 1], c=labels, cmap='viridis', alpha=0.7)
ax2.set_title('Sentence Embeddings + PCA')

plt.show()