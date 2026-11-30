# SQuAD RAG Retrieval Evaluation

A comparative evaluation of lexical and semantic retrieval methods for retrieval-augmented question answering using the Stanford Question Answering Dataset (SQuAD 1.1).

Developed as the final project for **IAN 620: Text Mining and Natural Language Processing** at the University of North Carolina at Greensboro.

## Project Overview

This project implements an end-to-end Retrieval-Augmented Generation (RAG) system that retrieves relevant text passages in response to natural-language questions and uses those passages to generate "context-grounded" answers.

The project compares traditional TF-IDF (Term Frequency - Inverse Document Frequency) retrieval with semantic retrieval using MiniLM sentence embeddings and ChromaDB. It also evaluates language model responses with and without retrieved context using a locally hosted Qwen3.5-4B model through Ollama.

## Research Objectives

- Compare lexical and semantic document retrieval.
- Evaluate retrieval performance using Hit@1 and Recall@3.
- Examine the effect of retrieved context on generated answers.
- Identify retrieval and generation failure modes.
- Investigate the potential for hybrid retrieval.
- Develop a reproducible NLP workflow.

## Dataset

**Stanford Question Answering Dataset (SQuAD 1.1)**

https://huggingface.co/datasets/rajpurkar/squad

Unique context passages serve as the searchable document collection, questions serve as retrieval queries, and reference answers are used for evaluation.

The training and validation context passages were combined and deduplicated to construct the document collection. Questions and reference answers were not included in the searchable document text.

### Dataset Summary

| Characteristic | Value |
|---|---:|
| Training question-answer records | 87,599 |
| Validation question-answer records | 10,570 |
| Total original records | 98,169 |
| Unique context passages | 20,958 |
| Duplicate context records removed | 77,211 |
| Unique Wikipedia article titles | 490 |
| Mean passage length | 117.25 words |
| Median passage length | 108 words |
| Maximum passage length | 653 words |

Each document contains a unique document ID, its original context passage, and the associated Wikipedia article title.

## Technology Stack

| Technology | Application |
|---|---|
| Python | Primary programming language |
| Hugging Face Datasets | Dataset loading |
| Pandas and NumPy | Data manipulation and numerical operations |
| Scikit-learn | TF-IDF vectorization and cosine similarity |
| Sentence Transformers | Semantic text embeddings |
| all-MiniLM-L6-v2 | Document and question encoding |
| PyTorch | Transformer computation and GPU acceleration |
| ChromaDB | Persistent vector storage and similarity search |
| Qwen3.5-4B | Answer generation |
| Ollama | Local language model inference |
| Jupyter Notebook | Implementation and experimentation |
| Matplotlib | Exploratory analysis and evaluation visualizations |

## Project Architecture

```text
SQuAD 1.1 Dataset
        |
        v
Unique Context Collection
(20,958 documents)
        |
        +---------------------------+
        |                           |
        v                           v
TF-IDF Vectorization        MiniLM-L6 Embeddings
        |                           |
        v                           v
Cosine Similarity          ChromaDB Vector Index
        |                           |
        v                           v
Lexical Top-3 Results      Semantic Top-3 Results
        |                           |
        +--> Retrieval Evaluation <-+
                                    |
                                    v
                          Grounded RAG Prompt
                                    |
                                    v
                           Qwen3.5-4B / Ollama
                                    |
                                    v
                          Answer Generation
                                    |
                                    v
                    Correctness and Grounding Evaluation
```

## Project Workflow

1. Load and explore SQuAD.
2. Construct a unique document collection.
3. Implement TF-IDF retrieval.
4. Generate semantic document embeddings.
5. Index documents and metadata in ChromaDB.
6. Implement Top-3 semantic retrieval.
7. Compare lexical and semantic retrieval.
8. Construct grounded RAG prompts.
9. Generate answers with and without RAG.
10. Evaluate retrieval and answer generation performance.
11. Investigate retrieval failures and model abstention.
12. Analyze results, limitations, and potential improvements.

## Implementation Details

### Lexical Retrieval — TF-IDF

Term Frequency–Inverse Document Frequency (TF-IDF) represents documents according to the frequency and relative importance of their constituent terms.

Questions are transformed using the same fitted TF-IDF vectorizer, and cosine similarity is calculated between the question vector and the document vectors to identify the three most relevant passages.

### Semantic Retrieval — MiniLM-L6

The `sentence-transformers/all-MiniLM-L6-v2` model represents both documents and questions as dense, 384-dimensional vectors.

Unlike TF-IDF, semantic embeddings can capture contextual relationships and similarities in meaning beyond exact keyword matches.

Document embeddings were generated in batches using GPU acceleration and normalized before indexing.

### Vector Database — ChromaDB

ChromaDB provides persistent storage for document embeddings, original context passages, document IDs, and article titles.

The project uses a persistent collection named `squad_contexts` with cosine distance for similarity-based retrieval.

Document embeddings are stored locally in the `chroma_db/` directory. The database is reconstructed by running the notebook and is excluded from version control.

### Answer Generation — Qwen3.5-4B

Qwen3.5-4B is executed locally through Ollama. The same language model and generation parameters are used for both the direct and retrieval-augmented generation conditions.

| Configuration | Value |
|---|---|
| Model | qwen3.5:4b |
| Provider | Ollama |
| Temperature | 0.0 |
| Context window | 4,096 tokens |
| Maximum generated tokens | 128 |
| Random seed | 42 |
| Thinking mode | Disabled |

The RAG prompt instructs the language model to answer using only the retrieved context and to indicate when insufficient information is available.

The direct generation condition receives the question without retrieved context.

## Experimental Results

### Retrieval Evaluation

Both retrieval methods were evaluated using the same 1,000 randomly sampled SQuAD validation questions, excluding the five questions used during the preliminary retrieval comparison.

Two metrics were used:

- **Hit@1:** The proportion of questions for which the correct reference passage was ranked first.
- **Recall@3:** The proportion of questions for which the correct reference passage appeared among the three highest-ranked results.

Since each SQuAD question has one designated reference passage, Recall@3 is equivalent to Hit@3 in this implementation.

| Metric | TF-IDF | MiniLM + ChromaDB | Improvement |
|---|---:|---:|---:|
| Hit@1 | 47.4% | 54.0% | +6.6 pp |
| Recall@3 | 64.6% | 71.8% | +7.2 pp |
| Correct passage ranked first | 474 | 540 | +66 |
| Correct passage within Top 3 | 646 | 718 | +72 |
| Top-3 retrieval failures | 354 | 282 | -72 |

![Retrieval Performance Comparison](results/retrieval_performance.png)

Semantic retrieval outperformed the lexical baseline on both aggregate retrieval metrics. MiniLM reduced Top-3 retrieval failures by approximately 20.3% relative to TF-IDF.

### Complementary Retrieval Performance

Although MiniLM demonstrated better overall retrieval performance, TF-IDF successfully retrieved the correct context for a substantial number of questions where MiniLM failed.

| Retrieval outcome | Questions | Percentage |
|---|---:|---:|
| Both methods succeeded | 531 | 53.1% |
| Only TF-IDF succeeded | 115 | 11.5% |
| Only MiniLM succeeded | 187 | 18.7% |
| Neither method succeeded | 167 | 16.7% |

Combining the Top-3 results from both methods resulted in the correct context being present for 833 of the 1,000 evaluated questions, representing a combined candidate coverage of **83.3%**.

This represents coverage across up to six distinct passages per question, rather than measured hybrid Recall@3.

These findings suggest that lexical and semantic retrieval have complementary strengths and provide empirical motivation for investigating hybrid retrieval with an appropriate reranking strategy.

### Answer Generation Evaluation

Five validation questions were manually evaluated to compare direct LLM generation with retrieval-augmented generation.

Generated responses were assessed for correctness relative to the known SQuAD answers and, for RAG responses, factual grounding within the retrieved passages.

| Answer assessment | Without RAG | With RAG |
|---|---:|---:|
| Fully correct | 2 | 4 |
| Partially correct | 0 | 1 |
| Incorrect | 3 | 0 |
| Strict answer accuracy | 40% | 80% |

Four of the five generated RAG answers were fully supported by the retrieved context, while one was partially supported.

These results demonstrate improvements within the examined examples. However, the small generation evaluation sample limits the extent to which these findings can be generalized.

### Representative Example

**Question:** Where is the Hyde Park Day School located?

**Reference answer:** The University of Chicago campus.

**Without RAG:** The model incorrectly identified a location in New South Wales, Australia, and supplied an unsupported street address.

**With RAG:** The model correctly identified the University of Chicago campus.

TF-IDF failed to retrieve the designated reference passage within its Top-3 results, whereas MiniLM retrieved it at rank one.

This example demonstrates how semantic retrieval and the incorporation of external evidence can correct an inaccurate response generated independently by the language model.

### Computational Performance

The project was developed and tested locally using an NVIDIA GTX 1660 SUPER with 6 GB of VRAM.

| Operation | Observed execution time |
|---|---:|
| Embedding 20,958 documents | 49.14 seconds |
| ChromaDB indexing | 24.00 seconds |
| Retrieval evaluation of 1,000 questions using both methods | 42.82 seconds |
| Mean direct LLM request | 2.05 seconds |
| Mean RAG LLM request | 3.80 seconds |

The generation times represent LLM request latency and exclude retrieval and prompt construction. These measurements are descriptive and may vary with hardware, model caching, and response length.

## Failure Analysis

Several retrieval and generation failure modes were identified during evaluation.

### Retrieval Failures

Both retrieval methods occasionally returned passages that were related to the question but did not contain the specific information needed to answer it.

Observed examples included:

- Retrieving passages about Genghis Khan without identifying the privileges granted to his generals.
- Retrieving unrelated monetary figures when asked about the cost of ancillary Super Bowl events.
- Retrieving unrelated historical and religious passages in response to an underspecified question about Martin Luther's wedding.

### Grounding Limitations

Successful retrieval did not always guarantee fully grounded generation.

In one example involving Video on Demand and High Definition content, the language model expressed greater certainty than the retrieved evidence supported. This demonstrated the importance of preserving uncertainty during answer generation.

### Model Abstention

Three semantic retrieval failures were separately examined to determine how the language model responded when insufficient evidence was available.

The model appropriately abstained in all three examined cases. Two responses followed the exact requested abstention format, while the third included an additional explanation.

These observations demonstrate appropriate behavior within the examined cases but do not establish a general abstention reliability rate.

## Limitations and Future Improvements

Potential improvements include:

- **Hybrid retrieval:** Combine lexical and semantic retrieval to capitalize on their complementary strengths.
- **Cross-encoder reranking:** Jointly process the question and candidate passages to obtain more detailed relevance scores before selecting the final retrieved passages.
- **Passage chunking:** Adjust passage lengths and potentially introduce overlapping chunks to better accommodate MiniLM's 256-token input length limitation.
- **Improved grounding instructions:** Encourage the language model to preserve uncertainty expressed within retrieved evidence and avoid unsupported conclusions.
- **Alternative embedding models:** Evaluate whether larger or retrieval-specific embedding models improve passage ranking.
- **Expanded generation evaluation:** Evaluate a larger and more diverse sample of validation questions to obtain more reliable answer correctness and grounding estimates.

These improvements were identified through the experimental results but were not directly implemented or evaluated within the scope of this project.

## Installation and Reproducibility

### Prerequisites

- Python 3.12 (tested using Python 3.12.10)
- Git
- Ollama
- Jupyter Notebook or Visual Studio Code with Jupyter support
- Internet access for the initial dataset, embedding model, and language model downloads
- Compatible NVIDIA GPU for optional CUDA acceleration

### 1. Clone the Repository

```powershell
git clone https://github.com/PQCourtney/SQuAD-RAG-Retrieval-Evaluation.git
cd SQuAD-RAG-Retrieval-Evaluation
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The `requirements.txt` file specifies the primary Python package versions used during development.

### Optional: NVIDIA GPU Acceleration

The original implementation was tested using PyTorch 2.8.0 with CUDA 12.8.

To reproduce this configuration on compatible hardware, install the CUDA-enabled PyTorch build before installing the remaining requirements:

```powershell
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

GPU acceleration is optional. The embedding implementation automatically selects CUDA when available and otherwise uses the CPU.

### 4. Install and Configure Ollama

Download and install Ollama:

https://ollama.com/download

Download the language model:

```powershell
ollama pull qwen3.5:4b
```

Verify that the model is available:

```powershell
ollama list
```

Ensure the Ollama application or server is running before executing the answer generation sections. The default local server address is `http://localhost:11434`.

### 5. Configure the Jupyter Kernel

```powershell
python -m ipykernel install --user --name squad-rag --display-name "IAN 620 - SQuAD RAG"
```

### 6. Execute the Notebook

Open `IAN_620_RAG_Final_Project.ipynb` in Visual Studio Code or launch Jupyter:

```powershell
jupyter notebook
```

Select the appropriate Python kernel and execute the notebook from beginning to end.

The notebook automatically:

- Downloads and loads SQuAD 1.1.
- Constructs the unique document collection.
- Downloads the MiniLM embedding model when necessary.
- Generates document embeddings.
- Creates and populates the persistent ChromaDB collection.
- Executes retrieval and generation experiments.
- Produces evaluation tables and visualizations.

The notebook uses fixed random seeds for question sampling and language model generation. However, generated responses and approximate retrieval results may vary across software versions and hardware configurations. Manual answer assessments should be reviewed whenever generated responses change.

No hosted LLM API credentials are required.

## Repository Structure

```text
SQuAD-RAG-Retrieval-Evaluation/
|
|-- IAN_620_RAG_Final_Project.ipynb
|-- README.md
|-- requirements.txt
|-- .gitignore
|
|-- results/
    |-- .gitkeep
```

- `IAN_620_RAG_Final_Project.ipynb` — Main project notebook containing implementation, experiments, evaluation, and conclusion.
- `requirements.txt` — Python dependencies and package versions.
- `results/` — Directory reserved for exported evaluation outputs and visualizations.
- `README.md` — Project documentation and reproduction instructions.
- `.gitignore` — Excludes local environments, generated databases, downloaded models, caches, credentials, and other unnecessary files.

## Conclusion

The results demonstrate the value of semantic retrieval and the incorporation of external evidence into language model generation.

MiniLM-L6 with ChromaDB outperformed the TF-IDF baseline on both aggregate retrieval metrics, while providing retrieved context improved answer correctness within the five manually evaluated generation examples.

The complementary performance of lexical and semantic retrieval also suggests that hybrid retrieval represents a promising direction for future investigation.

Although RAG does not eliminate retrieval errors or unsupported responses, it provides a practical approach to improving factual accuracy and grounding in question-answering applications.

## References and Resources

- SQuAD 1.1: https://huggingface.co/datasets/rajpurkar/squad
- MiniLM-L6-v2: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- Sentence Transformers: https://www.sbert.net/
- Scikit-learn: https://scikit-learn.org/
- ChromaDB: https://docs.trychroma.com/
- PyTorch: https://pytorch.org/
- Ollama: https://ollama.com/
- Qwen3.5: https://ollama.com/library/qwen3.5
- IAN 620 Project Guide: https://ali2449.github.io/IAN-620/final_project.html

## Project Status

Implementation and experimental evaluation completed.

Developed as an academic project for IAN 620: Text Mining and Natural Language Processing at the University of North Carolina at Greensboro.