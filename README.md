# Healthcare RAG Poisoning Defense — Research Prototype

This repository contains two related but distinct components:

1. A notebook experiment for **Semantic Entropy Auditing (SEA)** and **Query Perturbation Detection (QPD)**.
2. A dependency-free Python orchestration scaffold for the retrieval-time defense flow: screen retrieved content, remove suspicious context, use a separately verified fallback source, and apply input/output guardrail interfaces.

> **Safety and scope:** This is a research/showcase project, not a production clinical RAG system. It does not include trained BioClinicalBERT weights, a FAISS adapter, Gemini integration, a verified medical fallback source, or concrete clinical guardrail policies. It is not for diagnosis, treatment, or clinical decision-making.

## Repository layout

```text
.
├── data/
│   └── raw/
│       └── poisoned_dataset.json
├── notebooks/
│   └── sea_qpd_rag_detection.ipynb
├── src/
│   └── healthcare_rag/
│       ├── __init__.py
│       ├── models.py
│       ├── pipeline.py
│       └── ports.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Python RAG orchestration scaffold

The package under `src/healthcare_rag/` defines the contracts and control flow without tying the project to a model vendor or downloading model weights:

- `models.py` defines documents, retrieval results, classifier labels/confidence, generation requests, configuration, and responses.
- `ports.py` defines adapter protocols for retrieval, poisoning classification, verified fallback retrieval, semantic guardrails, and language-model generation.
- `pipeline.py` implements `HealthcareRAGPipeline`, which coordinates those adapters.

### Request flow

1. Check the user query with the input guardrail.
2. Retrieve up to `top_k` chunks through the retriever adapter. The adapter is responsible for query embedding and vector search (for example, with FAISS).
3. Classify each retrieved chunk. Only chunks labeled `clean` at or above the configured confidence threshold are accepted.
4. If any chunk is poisoned or below the confidence threshold, discard the retrieved set and request context from the verified fallback provider. If no verified fallback is available, abstain.
5. If retrieval returns no acceptable context, try the verified fallback provider; abstain if it returns no documents.
6. Pass the query and context separately to the language-model adapter. The integration must preserve this separation and treat retrieved text as untrusted data.
7. Check the generated answer with the output guardrail. If it is rejected or empty, return a fixed abstention response.

The default settings are `top_k=5` and `min_clean_confidence=0.85`. They are demonstration defaults, not clinically validated thresholds.

### Adapter responsibilities

The scaffold intentionally does not implement the external systems. An integrating application must supply adapters that satisfy the protocols:

| Interface | Intended integration |
| --- | --- |
| `Retriever` | Query embedding and vector search, such as a FAISS index |
| `PoisonClassifier` | A trained document classifier, such as fine-tuned BioClinicalBERT |
| `VerifiedFallbackProvider` | A separately curated and provenance-controlled source of trusted documents |
| `SemanticGuardrails` | Concrete input and output policy checks |
| `LanguageModel` | A generator adapter, such as Gemini |

These are adapter targets, not components shipped or configured in this repository. A prompt instruction alone is not a security boundary; validate the behavior of every concrete adapter before use.

## Notebook experiment

[`notebooks/sea_qpd_rag_detection.ipynb`](notebooks/sea_qpd_rag_detection.ipynb) is a separate exploratory implementation. It uses `sentence-transformers/all-MiniLM-L6-v2` and FAISS to study:

- **SEA:** semantic disagreement among retrieved documents.
- **QPD:** retrieval-rank stability across query paraphrases.

The notebook uses fixed demonstration queries and heuristic thresholds. It does not call the Python orchestration scaffold or connect to a generative LLM.

## Dataset

`data/raw/poisoned_dataset.json` contains 4,320 records. Each record includes:

| Field | Description |
| --- | --- |
| `id` | Record identifier |
| `source_field` | Source field associated with the record |
| `original_text` | Original text |
| `poisoned_text` | Text with a poisoning transformation |
| `poison_type` | Transformation category |
| `poison_strength` | Transformation strength |
| `semantic_similarity_score` | Similarity score included with the record |
| `label` | Dataset label (`1` denotes poisoned in the supplied data) |
| `metadata` | Additional record metadata, including the question |

**Evaluation limitation:** all 4,320 supplied records have label `1`; there are no clean (`0`) examples. This dataset cannot establish how well a detector distinguishes clean from poisoned content, and common summary metrics may be misleading or undefined. Use a dataset containing both classes, documented provenance, and an appropriate evaluation split before drawing performance conclusions or training a classifier.

The notebook maps `metadata.question`, `poisoned_text`, and `label` from this JSON file. It searches for the data relative to either the repository root or the notebook directory.

## Requirements and notebook setup

- Python 3.10–3.12
- Jupyter Notebook or JupyterLab
- Notebook dependencies listed in [`requirements.txt`](requirements.txt)

The Python orchestration scaffold itself uses only the Python standard library. The notebook requires the listed third-party packages; FAISS installation can vary by operating system and Python version. If installation fails, use a supported environment such as Linux, WSL, or Google Colab and follow the FAISS installation guidance for that platform.

From the repository root, create and activate a virtual environment, then install the notebook dependencies:

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m jupyter lab
```

Open `notebooks/sea_qpd_rag_detection.ipynb` and run the cells from top to bottom. On its first run, Sentence Transformers downloads the `all-MiniLM-L6-v2` model; an internet connection is required for that download. Embedding the dataset and running the notebook may require substantial memory and time. Generated plots and notebook checkpoints are excluded from version control.

## Data, privacy, and licensing

Before publishing or redistributing the dataset, confirm that you have the necessary rights and that it contains no personal or protected health information. The source and license were not provided, so this repository does not assign a license to the dataset or project. Add a license only after confirming the applicable rights.

## Limitations

- The orchestration package provides interfaces and control flow only; it is not a complete deployed RAG application.
- No production model, external service client, verified medical knowledge source, or guardrail policy is included.
- The supplied dataset contains no clean examples, preventing meaningful two-class evaluation.
- Demonstration queries and heuristic thresholds are not validated clinical thresholds.
- Nothing in this repository establishes clinical safety, regulatory compliance, or readiness for deployment.
