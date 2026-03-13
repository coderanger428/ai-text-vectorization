# AI Text Vectorization

This repository demonstrates how text can be converted into numerical representations (vectors) for analysis, visualization, and semantic search.  
It contains two Python scripts: a visualization demo and an interactive semantic search application.

---

## Overview

Text vectorization transforms natural language into numeric vectors that machine learning models can process.  
This project shows two common approaches:

- **TF-IDF (Term Frequency–Inverse Document Frequency)** — statistical word weighting
- **Sentence embeddings** — neural network representations capturing semantic meaning

The repository includes:

- A **visual demonstration** of vectorization techniques
- A **working semantic search application** for exploring meaning-based search

---

## Repository Structure

```
ai-text-vectorization/
│
├── vectorization_demo.py
├── semantic_search_app.py
├── run.bat
├── run.sh
└── README.md
```

---

## File 1: `vectorization_demo.py`

A demonstration script that compares two vectorization methods.

### What it does

- Loads **100 documents** from the  
  **20 Newsgroups dataset**
- Uses documents from two topics:
  - baseball
  - space
- Converts the documents into vectors using:
  - **TF-IDF**
  - **sentence embeddings**
- Reduces the vectors to **2 dimensions** using **Principal Component Analysis (PCA)**
- Displays a side-by-side visualization

### Purpose

The visualization shows how different vectorization methods separate topics in semantic space.

---

## File 2: `semantic_search_app.py`

An interactive semantic search application built with **Streamlit**.

### What it does

The application allows users to store sentences and search them by **meaning** rather than exact keywords.

Example:

Query:
```
animals that make good pets
```

Results may include sentences about **cats or dogs**, even if those exact words do not appear in the query.

---

## Features

### Document Input

Users can:

- Type sentences directly
- Upload `.txt` files containing many sentences

### Semantic Search

Sentences are converted into vectors using a **pretrained embedding model**.  
Search queries are also embedded and compared using **cosine similarity**.

Similarity scores range from:

```
0.0  → unrelated
1.0  → identical meaning
```

### Result Display

Results are color-coded:

- **Green** → high similarity
- **Yellow** → medium similarity
- **Blue** → low similarity

### Persistent Storage

Documents are automatically saved to:

```
my_docs.pkl
```

This allows the application to retain previously added text across sessions.

### Sample Data

The application includes **15 example sentences** covering topics such as:

- animals
- travel
- food
- daily activities

### Reset Function

A reset button restores the default document set.

### Offline Operation

After the first run downloads the embedding model, the application works **offline**.

---

## Installation

### Requirements

Python 3.9 or newer.

Recommended packages:

```
streamlit
scikit-learn
sentence-transformers
matplotlib
numpy
```

Install dependencies:

```
pip install -r requirements.txt
```

---

## Running the Project

### Windows

Double-click:

```
run.bat
```

### Mac / Linux

Run in a terminal:

```
./run.sh
```

The Streamlit application will open in a web browser.

---

## Example Use Cases

Create a personal searchable knowledge base.

Examples:

Search query:
```
animals that make good pets
```

Possible results:

```
Cats are independent pets that enjoy quiet environments.
Dogs are loyal animals that bond closely with humans.
```

Search query:

```
places to visit
```

Possible results:

```
Kyoto is famous for its temples and historic streets.
Paris is known for its art, culture, and architecture.
```

Users can upload `.txt` files containing hundreds of sentences to build larger collections.

---

## Educational Purpose

The two scripts serve different roles:

**vectorization_demo.py**

Demonstrates how vectorization transforms text into numerical space and visually separates topics.

**semantic_search_app.py**

Applies vectorization to a real task: searching documents based on meaning.

Together they illustrate the core idea behind modern **semantic search systems**.

---

## Concepts Demonstrated

- text vectorization
- TF-IDF
- sentence embeddings
- cosine similarity
- dimensionality reduction
- semantic search
- knowledge base creation

---

## License

This project is provided for educational and demonstration purposes.