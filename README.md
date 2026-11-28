# SQuAD RAG Retrieval Evaluation

A comparative evaluation of lexical and semantic retrieval methods for retrieval-augmented question answering using the Stanford Question Answering Dataset (SQuAD 1.1).

Developed as the final project for IAN 620: Text Mining and Natural Language Processing at the University of North Carolina at Greensboro.

## Project Overview

This project implements an end-to-end Retrieval-Augmented Generation (RAG) system that retrieves relevant text passages in response to natural-language questions and uses those passages to generate context-grounded answers.

The project compares traditional TF-IDF retrieval with semantic retrieval using MiniLM sentence embeddings and ChromaDB. It also evaluates language model responses with and without retrieved context.

## Research Objectives

- Compare lexical and semantic document retrieval.
- Evaluate retrieval performance using Hit@1 and Recall@3.
- Examine the effect of retrieved context on generated answers.
- Identify retrieval and generation failure modes.
- Develop a reproducible NLP workflow.

## Dataset

Stanford Question Answering Dataset (SQuAD 1.1)

https://huggingface.co/datasets/rajpurkar/squad

Unique context passages serve as the searchable document collection, questions serve as retrieval queries, and reference answers are used for evaluation.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Sentence Transformers
- all-MiniLM-L6-v2
- ChromaDB
- Ollama
- Jupyter Notebook
- Matplotlib

## Project Workflow

1. Load and explore SQuAD.
2. Construct a unique document collection.
3. Implement TF-IDF retrieval.
4. Generate semantic embeddings.
5. Index documents in ChromaDB.
6. Implement Top-3 semantic retrieval.
7. Construct grounded RAG prompts.
8. Generate answers with and without RAG.
9. Evaluate retrieval and answer performance.
10. Analyze results and limitations.

## Evaluation

Retrieval evaluation will use Hit@1 and Recall@3. Generated answers will be compared with reference SQuAD answers and assessed for factual grounding in retrieved passages.

## Repository Structure

- `IAN_620_RAG_Final_Project.ipynb` — Main project notebook.
- `requirements.txt` — Python dependencies.
- `results/` — Evaluation outputs and visualizations.
- `README.md` — Project documentation.
- `.gitignore` — Excluded local and generated files.

## Project Status

Under development.

Implementation details, experimental results, limitations, and reproducibility instructions will be added as the project progresses.