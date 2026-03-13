import os

os.environ["HF_TOKEN"] = "your hf_token here"

import streamlit as st
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
from pathlib import Path
import os


# ===== SIMPLE SEARCH CLASS =====
class SimpleSearch:
    def __init__(self):
        self.model = None
        self.documents = []
        self.embeddings = None
        self.db_file = "my_docs.pkl"

    def load_model(self):
        """Load model once and keep it"""
        if self.model is None:
            with st.spinner(
                "Loading AI model... (this takes a few seconds first time)"
            ):
                self.model = SentenceTransformer("all-MiniLM-L6-v2")
        return self.model

    def add_docs(self, new_docs):
        """Add documents and create embeddings"""
        if not new_docs:
            return 0

        # Filter out empty strings
        new_docs = [doc.strip() for doc in new_docs if doc.strip()]

        if not new_docs:
            return 0

        # Load model
        model = self.load_model()

        # Add to document list
        start_idx = len(self.documents)
        self.documents.extend(new_docs)

        # Create embeddings for new docs
        new_embeddings = model.encode(new_docs)

        # Update embeddings array
        if self.embeddings is None:
            self.embeddings = new_embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, new_embeddings])

        # Save automatically
        self.save()
        return len(new_docs)

    def search(self, query, top_k=5):
        """Search for similar documents"""
        if not self.documents or self.embeddings is None:
            return []

        # Load model and encode query
        model = self.load_model()
        query_emb = model.encode([query])

        # Calculate similarities
        similarities = cosine_similarity(query_emb, self.embeddings)[0]

        # Get top results
        top_indices = similarities.argsort()[-top_k:][::-1]

        results = []
        for idx in top_indices:
            results.append(
                {"text": self.documents[idx], "score": float(similarities[idx])}
            )

        return results

    def save(self):
        """Save to file"""
        try:
            data = {"documents": self.documents, "embeddings": self.embeddings}
            with open(self.db_file, "wb") as f:
                pickle.dump(data, f)
            return True
        except:
            return False

    def load(self):
        """Load from file"""
        try:
            if Path(self.db_file).exists():
                with open(self.db_file, "rb") as f:
                    data = pickle.load(f)
                self.documents = data["documents"]
                self.embeddings = data["embeddings"]
                return True
        except:
            pass
        return False

    def reset(self):
        """Reset to empty"""
        self.documents = []
        self.embeddings = None
        if Path(self.db_file).exists():
            os.remove(self.db_file)


# ===== INITIAL DOCUMENTS =====
INITIAL_DOCS = [
    "Cats make great pets and are very independent",
    "Dogs are loyal companions who love to play",
    "Python is a popular programming language",
    "Machine learning teaches computers to learn",
    "Paris is famous for the Eiffel Tower",
    "Tokyo has amazing technology and food",
    "Pizza comes from Italy and is delicious",
    "Sushi is raw fish with rice and vegetables",
    "Yoga helps with flexibility and stress",
    "Running is great exercise for your heart",
    "Basketball was invented in Massachusetts",
    "Swimming works out your entire body",
    "Coffee helps people wake up in the morning",
    "Chocolate comes from cacao beans",
    "The Grand Canyon is in Arizona",
]

# ===== STREAMLIT UI =====
st.set_page_config(page_title="Semantic Search", page_icon="🔎", layout="wide")

st.title("🔎 Semantic Search with File Upload")
st.markdown("---")

# Initialize search engine
if "search_engine" not in st.session_state:
    st.session_state.search_engine = SimpleSearch()
    # Try to load existing docs, or use initial ones
    if not st.session_state.search_engine.load():
        st.session_state.search_engine.add_docs(INITIAL_DOCS)

# Initialize session state for file handling
if "file_processed" not in st.session_state:
    st.session_state.file_processed = False
if "current_file_docs" not in st.session_state:
    st.session_state.current_file_docs = []

# Create two columns
col1, col2 = st.columns([1, 1.5])

with col1:
    st.subheader("📚 Document Management")

    # Show document count
    doc_count = len(st.session_state.search_engine.documents)
    st.metric("Total Documents", doc_count)

    # Add new documents section
    st.subheader("➕ Add Documents")

    # METHOD 1: Type a sentence
    with st.expander("📝 Type a sentence", expanded=True):
        new_doc = st.text_input(
            "Enter a sentence:",
            key="typed_doc",
            placeholder="e.g., I love learning new things",
        )
        if st.button("Add Sentence", key="add_sentence_btn", use_container_width=True):
            if new_doc.strip():
                count = st.session_state.search_engine.add_docs([new_doc])
                if count > 0:
                    st.success(f"✅ Added: '{new_doc[:50]}...'")
                    st.rerun()
            else:
                st.warning("Please enter a sentence")

    # METHOD 2: Upload a file (FIXED VERSION)
    with st.expander("📁 Upload a text file", expanded=True):
        st.markdown("**Create a .txt file with one sentence per line**")

        # File uploader
        uploaded_file = st.file_uploader(
            "Choose a text file",
            type=["txt"],
            key="file_uploader",
            help="Upload a .txt file with one sentence per line",
        )

        # Process file when uploaded
        if uploaded_file is not None:
            try:
                # Read and decode the file
                content = uploaded_file.read().decode("utf-8")

                # Split into lines and clean
                file_docs = []
                for line in content.split("\n"):
                    line = line.strip()
                    if line:  # Skip empty lines
                        file_docs.append(line)

                if file_docs:
                    st.success(f"📄 Found {len(file_docs)} sentences in file")

                    # Store in session state
                    st.session_state.current_file_docs = file_docs

                    # Show preview
                    with st.expander("Preview"):
                        for i, doc in enumerate(file_docs[:5]):
                            st.text(
                                f"{i+1}. {doc[:100]}{'...' if len(doc) > 100 else ''}"
                            )
                        if len(file_docs) > 5:
                            st.text(f"... and {len(file_docs) - 5} more")

                    # Add button - THIS IS THE FIXED PART
                    if st.button(
                        f"✅ Add {len(file_docs)} Sentences to Database",
                        key="add_file_btn",
                        use_container_width=True,
                        type="primary",
                    ):
                        count = st.session_state.search_engine.add_docs(file_docs)
                        if count > 0:
                            st.success(f"✅ Successfully added {count} documents!")
                            # Clear the file uploader by resetting the key
                            st.session_state.file_processed = True
                            st.rerun()
                else:
                    st.warning("⚠️ No valid sentences found in file")

            except Exception as e:
                st.error(f"Error reading file: {e}")

    # View all documents
    with st.expander("📖 View All Documents", expanded=False):
        if st.session_state.search_engine.documents:
            for i, doc in enumerate(st.session_state.search_engine.documents):
                st.text(f"{i+1}. {doc}")
        else:
            st.info("No documents yet")

with col2:
    st.subheader("🔍 Semantic Search")

    # Search input
    query = st.text_input(
        "What are you looking for?",
        placeholder="e.g., animals, food, technology, travel...",
        key="search_query",
    )

    # Number of results
    k = st.slider("Number of results:", 3, 10, 5)

    # Search button
    if st.button("🔎 Search", type="primary", use_container_width=True) and query:
        with st.spinner("Searching..."):
            results = st.session_state.search_engine.search(query, k)

        if results:
            st.subheader(f"📊 Top {len(results)} Results for: '{query}'")

            for i, r in enumerate(results):
                # Color based on score
                if r["score"] > 0.6:
                    st.success(f"**{r['score']:.3f}** | {r['text']}")
                elif r["score"] > 0.4:
                    st.warning(f"**{r['score']:.3f}** | {r['text']}")
                else:
                    st.info(f"**{r['score']:.3f}** | {r['text']}")
        else:
            st.warning("No results found. Try a different query or add more documents.")

    # Example queries
    st.markdown("---")
    st.markdown("**Try these example queries:**")
    ex_col1, ex_col2, ex_col3 = st.columns(3)

    with ex_col1:
        if st.button("🐱 Pets", use_container_width=True):
            query = "animals that make good pets"
            results = st.session_state.search_engine.search(query, k)
            if results:
                st.session_state["example_results"] = results
                st.session_state["example_query"] = query
                st.rerun()

    with ex_col2:
        if st.button("✈️ Travel", use_container_width=True):
            query = "places to visit on vacation"
            results = st.session_state.search_engine.search(query, k)
            if results:
                st.session_state["example_results"] = results
                st.session_state["example_query"] = query
                st.rerun()

    with ex_col3:
        if st.button("🍕 Food", use_container_width=True):
            query = "things people like to eat"
            results = st.session_state.search_engine.search(query, k)
            if results:
                st.session_state["example_results"] = results
                st.session_state["example_query"] = query
                st.rerun()

    # Show example results if they exist
    if "example_results" in st.session_state:
        st.markdown(f"**Results for '{st.session_state['example_query']}':**")
        for r in st.session_state["example_results"]:
            if r["score"] > 0.6:
                st.success(f"**{r['score']:.3f}** | {r['text']}")
            elif r["score"] > 0.4:
                st.warning(f"**{r['score']:.3f}** | {r['text']}")
            else:
                st.info(f"**{r['score']:.3f}** | {r['text']}")

# Sidebar
with st.sidebar:
    st.subheader("ℹ️ About")
    st.write(
        """
    **Semantic Search** finds documents by meaning, not just keywords.
    
    **How it works:**
    1. Documents become vectors (embeddings)
    2. Your query becomes a vector
    3. We find the closest matches
    4. Score = similarity (0-1, higher = better)
    """
    )

    st.subheader("💾 Database")
    st.write(f"📊 Documents: {len(st.session_state.search_engine.documents)}")

    col_reset, col_save = st.columns(2)

    with col_reset:
        if st.button("🔄 Reset", use_container_width=True):
            st.session_state.search_engine.reset()
            st.session_state.search_engine.add_docs(INITIAL_DOCS)
            st.success("Reset to default!")
            st.rerun()

    with col_save:
        if st.button("💿 Save", use_container_width=True):
            if st.session_state.search_engine.save():
                st.success("Saved!")
            else:
                st.error("Save failed")

    st.caption("🔒 100% offline - all data stays on your computer")
