# SQuAD RAG Retrieval Evaluation

A comparative evaluation of lexical and semantic retrieval methods for retrieval-augmented question answering using the Stanford Question Answering Dataset (SQuAD 1.1).

Developed as the final project for **IAN 620: Text Mining and Natural Language Processing** at the University of North Carolina at Greensboro.

## Project Overview

This project implements an end-to-end Retrieval-Augmented Generation (RAG) system that retrieves relevant text passages in response to natural-language questions and uses those passages to generate context-grounded answers.

The project compares traditional TF-IDF (Term Frequency–Inverse Document Frequency) retrieval with semantic retrieval using MiniLM sentence embeddings and ChromaDB. It also evaluates language model responses with and without retrieved context using a locally hosted Qwen3.5-4B model through Ollama.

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

The training and validation context passages were combined and deduplicated to construct the document collection. Questions and reference answers were not included as separate fields in the searchable document text. Validation contexts were intentionally included in the corpus because the experiment measures retrieval of known reference passages from an indexed collection, rather than generalization to an unseen document collection.

### Dataset Summary

| Characteristic | Value |
|---|---:|
| Training question-answer records | 87,599 |
| Validation question-answer records | 10,570 |
| Total original records | 98,169 |
| Unique context passages | 20,958 |
| Repeated context records removed | 77,211 |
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
Unique Context Collection (20,958 documents)
        |
        +-------------------------------+
        |                               |
        v                               v
TF-IDF Vectorization            MiniLM-L6 Embeddings
        |                               |
        v                               v
Cosine Similarity               ChromaDB Vector Index
        |                               |
        v                               v
Lexical Top-3 Results           Semantic Top-3 Results
        |                               |
        +--> Retrieval Evaluation <-----+
                                        |
                                        v
                              Grounded RAG Prompt
                                        |
                                        v
Question-only Prompt -------> Qwen3.5-4B / Ollama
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

The project uses scikit-learn's default `TfidfVectorizer` to represent the document collection. Questions are transformed using the same fitted vectorizer, and cosine similarity is calculated between the question vector and the document vectors to identify the three most relevant passages.

### Semantic Retrieval — MiniLM-L6

The `sentence-transformers/all-MiniLM-L6-v2` model represents both documents and questions as dense, 384-dimensional vectors.

Unlike TF-IDF, semantic embeddings can capture relationships and similarities in meaning beyond exact keyword matches.

Document embeddings were generated in batches of 32 using GPU acceleration and normalized before indexing. The resulting embedding matrix had a shape of `(20958, 384)` and occupied approximately 30.70 MiB in float32 format.

### Vector Database — ChromaDB

ChromaDB provides persistent storage for document embeddings, original context passages, document IDs, and article titles.

The project uses a persistent collection named `squad_contexts` with cosine distance and an HNSW (Hierarchical Navigable Small World) approximate nearest-neighbor index for similarity-based retrieval. Documents are indexed in batches of 500 using upsert operations.

Document embeddings are stored locally in the `chroma_db/` directory. The database can be reconstructed by running the notebook and is excluded from version control.

### Answer Generation — Qwen3.5-4B

Qwen3.5-4B is executed locally through Ollama. The same language model and generation parameters are used for both the direct and retrieval-augmented generation conditions.

| Configuration | Value |
|---|---|
| Model | `qwen3.5:4b` |
| Provider | Ollama |
| Temperature | 0.0 |
| Context window | 4,096 tokens |
| Maximum generated tokens | 128 |
| Random seed | 42 |
| Thinking mode | Disabled |

The RAG prompt includes the three passages retrieved by MiniLM and ChromaDB and instructs the language model to answer using only the retrieved context. If sufficient evidence is unavailable, the model is instructed to respond with:

> Insufficient context to answer the question.

The direct generation condition receives the question without retrieved context. The comparison therefore evaluates the combined effect of retrieved evidence and context-grounding instructions.

## Experimental Results

The following retrieval statistics correspond to the final exported 1,000-question evaluation in `results/retrieval_evaluation.csv` and `results/retrieval_metrics.csv`.

### Retrieval Evaluation

Both retrieval methods were evaluated using the same 1,000 randomly sampled SQuAD validation questions, excluding the five questions used during the preliminary retrieval comparison. A fixed random seed of 42 was used for sampling.

Two metrics were used:

- **Hit@1:** The proportion of questions for which the designated reference passage was ranked first.
- **Recall@3:** The proportion of questions for which the designated reference passage appeared among the three highest-ranked results.

Since each SQuAD question has one designated reference passage, Recall@3 is equivalent to Hit@3 in this implementation.

| Metric | TF-IDF | MiniLM + ChromaDB | Improvement |
|---|---:|---:|---:|
| Hit@1 | 47.4% | 54.6% | +7.2 pp |
| Recall@3 | 64.6% | 72.3% | +7.7 pp |
| Correct passage ranked first | 474 | 546 | +72 |
| Correct passage within Top 3 | 646 | 723 | +77 |
| Top-3 retrieval failures | 354 | 277 | -77 |

*pp = percentage points.*

![Retrieval Performance Comparison](results/retrieval_performance.png)

Semantic retrieval outperformed the lexical baseline on both aggregate retrieval metrics. MiniLM reduced Top-3 retrieval failures by approximately 21.8% relative to TF-IDF.

### Complementary Retrieval Performance

Although MiniLM demonstrated better overall retrieval performance, TF-IDF successfully retrieved the correct context for a substantial number of questions where MiniLM failed.

| Retrieval outcome | Questions | Percentage |
|---|---:|---:|
| Both methods succeeded | 535 | 53.5% |
| Only TF-IDF succeeded | 111 | 11.1% |
| Only MiniLM succeeded | 188 | 18.8% |
| Neither method succeeded | 166 | 16.6% |

Combining the Top-3 results from both methods resulted in the designated reference passage being present for 834 of the 1,000 evaluated questions, representing a combined candidate coverage of **83.4%**.

This represents coverage across up to six distinct passages per question, rather than measured hybrid Recall@3. The combined candidate coverage was 11.1 percentage points higher than the semantic retrieval method alone.

These findings suggest that lexical and semantic retrieval have complementary strengths and provide empirical motivation for investigating hybrid retrieval with an appropriate reranking strategy. A hybrid retrieval and reranking system was not directly implemented or evaluated in this project.

### Answer Generation Evaluation

Five previously examined validation questions were manually evaluated to compare direct LLM generation with retrieval-augmented generation.

Generated responses were assessed for correctness relative to the known SQuAD answers and, for RAG responses, factual grounding within the retrieved passages.

| Answer assessment | Without RAG | With RAG |
|---|---:|---:|
| Fully correct | 2 | 4 |
| Partially correct | 0 | 1 |
| Incorrect | 3 | 0 |
| Strict answer accuracy | 40% | 80% |

Four of the five generated RAG answers were fully supported by the retrieved context, while one was partially supported. All five questions had their designated reference passage retrieved in the semantic Top-3 results.

These results demonstrate improvements within the examined examples. However, the small generation evaluation sample and reuse of the preliminary questions limit the extent to which these findings can be generalized.

### Representative Example

**Question:** Where is the Hyde Park Day School located?

**Reference answer:** The University of Chicago campus.

**Without RAG:** The model incorrectly identified a location in New South Wales, Australia, and supplied an unsupported street address.

**With RAG:** The model correctly identified the University of Chicago campus.

TF-IDF failed to retrieve the designated reference passage within its Top-3 results, whereas MiniLM retrieved it at rank one.

This example demonstrates how semantic retrieval and the incorporation of external evidence can correct an inaccurate response generated independently by the language model.

### Computational Performance

The project was developed and tested locally using Python 3.12.10, an NVIDIA GTX 1660 SUPER with 6 GB of VRAM, and PyTorch 2.8.0 with CUDA 12.8.

As a reference, an earlier recorded execution produced the following timings. These are illustrative hardware-specific measurements, not timings from the final exported retrieval evaluation above.

| Operation | Observed execution time (earlier run) |
|---|---:|
| Embedding 20,958 documents | 49.93 seconds |
| ChromaDB upsert into an existing collection | 31.85 seconds |
| Retrieval evaluation of 1,000 questions using both methods | 46.34 seconds |
| Mean direct LLM request | 2.16 seconds |
| Mean RAG LLM request | 3.98 seconds |

The generation times represent LLM request latency and exclude retrieval and prompt construction. These measurements are descriptive and may vary with hardware, index state, model caching, and response length.

## Failure Analysis

Several retrieval and generation failure modes were identified during evaluation.

### Retrieval Failures

Both retrieval methods occasionally returned passages that were related to the question but did not contain the specific information needed to answer it.

Three semantic retrieval failures were examined from the final evaluation:

| Question | Reference answer | Observed retrieval failure |
|---|---|---|
| Which company has been able to air multiple ads at a steep discount? | Anheuser-Busch InBev | Retrieved passages about telecommunications pricing and advertising revenue rather than the specific advertising agreement. |
| How early did Luther say he had to awaken every day? | At four | Retrieved passages concerning Luther, including a discussion of sleep, without identifying the time at which he awakened. |
| What are colloblasts? | Specialized mushroom-shaped cells in the outer layer of the epidermis | Retrieved unrelated passages concerning Slavic populations and human genetic classification instead of the biological definition. |

The first two examples illustrate how broad topical similarity may not identify a specific contextual relationship or fact. The third example illustrates a substantial semantic mismatch involving specialized terminology, although the exact cause of the mismatch was not established.

### Grounding Limitations

Successful retrieval did not always guarantee fully grounded generation.

In one example involving Video on Demand and High Definition content, the language model began its answer with a definitive "No" despite the retrieved evidence indicating that there was no current indication of additional services. The response was manually classified as partially correct and partially grounded because it expressed greater certainty than the evidence supported.

This demonstrated the importance of preserving uncertainty during answer generation.

### Model Abstention

All three examined semantic retrieval failures produced the exact requested abstention response:

> Insufficient context to answer the question.

| Abstention assessment | Result |
|---|---:|
| Semantic retrieval failures examined | 3 |
| Appropriate abstentions | 3/3 |
| Exact abstention format compliance | 3/3 |

These observations demonstrate appropriate behavior within the examined cases but do not establish a general abstention reliability rate.

## Limitations and Future Improvements

### Experimental Limitations

- **Reference-passage evaluation:** Retrieval performance was evaluated based on the designated SQuAD reference passage. Other passages may contain sufficient evidence to answer the same question; missing the designated passage does not necessarily mean that all retrieved information is irrelevant.
- **Embedding input length:** MiniLM has a maximum input length of 256 tokens. Longer passages may be truncated during embedding generation, although the original full passages are retained in ChromaDB.
- **Generation sample size:** The generation comparison was limited to five manually evaluated questions, and the abstention analysis was limited to three semantic retrieval failures.
- **Retrieval reproducibility:** Minor variations in semantic retrieval performance were observed across repeated executions despite using the same validation questions. Approximate nearest-neighbor indexing, repeated upserts, and computational variation are possible contributors, but the exact cause was not isolated. The overall advantage of semantic retrieval over TF-IDF remained consistent across the observed runs.
- **Manual assessments:** Answer correctness, grounding, and failure descriptions require manual review when regenerated responses or sampled failure questions change.

### Potential Improvements

- **Hybrid retrieval:** Combine lexical and semantic retrieval to capitalize on their complementary strengths and retain exact terminology where it is useful.
- **Cross-encoder reranking:** Jointly process the question and candidate passages to obtain more detailed relevance scores before selecting the final retrieved passages.
- **Passage chunking:** Adjust passage lengths and potentially introduce overlapping chunks to better accommodate MiniLM's input length limitation.
- **Improved grounding instructions:** Encourage the language model to preserve uncertainty expressed within retrieved evidence and avoid unsupported conclusions.
- **Alternative embedding models:** Evaluate whether larger, retrieval-specific, or domain-specific embedding models improve passage ranking, particularly for specialized terminology.
- **Expanded generation evaluation:** Evaluate a larger and more diverse sample of validation questions to obtain more reliable answer correctness and grounding estimates.
- **Evaluation reproducibility:** Associate manual assessments with unique question IDs and archive retrieval outputs from individual experimental runs.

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

GitHub authorization is required if the repository is private.

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The `requirements.txt` file specifies the primary Python package versions used during development.

#### Optional: NVIDIA GPU Acceleration

The original implementation was tested using PyTorch 2.8.0 with CUDA 12.8. To reproduce this configuration on compatible hardware, use the following installation commands instead of the standard dependency installation above:

```powershell
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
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
python -m ipykernel install --user --name ian620-squad-rag --display-name "IAN 620 - SQuAD RAG"
```

### 6. Execute the Notebook

Open `IAN_620_RAG_Final_Project.ipynb` in Visual Studio Code or launch Jupyter from the repository root:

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

For a fresh index construction, start with no `chroma_db/` directory. If an existing database needs to be preserved, stop the notebook kernel before renaming the database directory to `chroma_db_backup/` (use another unused name if that backup already exists).

The notebook uses fixed random seeds for question sampling and language model generation. However, generated responses and approximate retrieval results may vary across executions, index states, software versions, and hardware configurations.

The exported results represent a snapshot of the final evaluation. When repeating the experiment, review the manually assigned answer and failure assessments against the newly observed outputs before recalculating or exporting those evaluations. Update the conclusion, README statistics, CSV exports, and figure together if results change.

No hosted LLM API credentials are required.

## Repository Structure

```text
SQuAD-RAG-Retrieval-Evaluation/
├── IAN_620_RAG_Final_Project.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── results/
    ├── .gitkeep
    ├── answer_evaluation.csv
    ├── failure_analysis.csv
    ├── retrieval_evaluation.csv
    ├── retrieval_metrics.csv
    └── retrieval_performance.png
```

- `IAN_620_RAG_Final_Project.ipynb` — Main project notebook containing implementation, experiments, evaluation, and conclusion.
- `requirements.txt` — Python dependencies and package versions.
- `results/answer_evaluation.csv` — Direct and RAG answers with manual correctness and grounding assessments.
- `results/failure_analysis.csv` — Manual assessments of the examined semantic retrieval failures.
- `results/retrieval_evaluation.csv` — Individual retrieval results for 1,000 validation questions.
- `results/retrieval_metrics.csv` — Aggregate Hit@1 and Recall@3 metrics.
- `results/retrieval_performance.png` — Comparative retrieval performance visualization.
- `README.md` — Project documentation and reproduction instructions.
- `.gitignore` — Excludes local environments, generated databases, downloaded models, caches, credentials, and other unnecessary files.

## Conclusion

The results demonstrate the value of semantic retrieval and the incorporation of external evidence into language model generation.

MiniLM-L6 with ChromaDB outperformed the TF-IDF baseline on both aggregate retrieval metrics, achieving a Hit@1 of 54.6% and a Recall@3 of 72.3%, compared with 47.4% and 64.6% for TF-IDF. Providing retrieved context also improved strict answer correctness from 40% to 80% within the five manually evaluated generation examples.

The complementary performance of lexical and semantic retrieval resulted in a combined candidate coverage of 83.4%, suggesting that hybrid retrieval represents a promising direction for future investigation. This combined coverage is not a measurement of a completed hybrid reranking system.

Although RAG does not eliminate retrieval errors or unsupported responses, it provides a practical approach to improving factual accuracy and grounding in question-answering applications. In the three separately examined retrieval failures, the language model appropriately abstained rather than generating unsupported answers.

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
