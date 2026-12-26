# GPT-NER Implementation

Prompt-based Named Entity Recognition (NER) application and evaluation pipeline inspired by the GPT-NER approach. Uses Groq's `llama-3.1-8b-instant` model to enclose entities in `@@Entity##LABEL` markers (`PER`, `ORG`, `LOC`, `MISC`), parses structured entities via regular expressions, and benchmarks performance against CoNLL-2003 with `seqeval`.

Live demo: [gpt-ner.streamlit.app](https://gpt-ner.streamlit.app/)

## Repository Contents

- `app.py`: Streamlit web interface for interactive entity tagging and structured extraction.
- `prepare_data.py`: Downloads the first 1,500 training rows from `eriktks/conll2003` and writes `dataset_conll_1500.json`.
- `to_csv.py`: Utility script to convert JSON token/label records into CSV format.
- `evaluate.py`: Runs batch LLM inference with HTTP 429 rate-limit retry handling and computes Precision, Recall, and F1 via `seqeval`.
- `evaluation_results.txt`: Recorded benchmark output from the CoNLL-2003 subset evaluation.

## Benchmark Results (CoNLL-2003, 1,500 Rows)

From `evaluation_results.txt` (2,779 entity spans):

| Entity | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| `PER` | 0.83 | 0.88 | 0.85 | 870 |
| `LOC` | 0.75 | 0.84 | 0.79 | 957 |
| `ORG` | 0.62 | 0.45 | 0.52 | 518 |
| `MISC` | 0.12 | 0.51 | 0.19 | 434 |
| **Micro avg** | 0.48 | 0.73 | 0.58 | 2,779 |
| **Macro avg** | 0.58 | 0.67 | 0.59 | 2,779 |
| **Weighted avg** | 0.65 | 0.73 | 0.67 | 2,779 |

## Configuration & Run Locally

Requirements: Python 3.10+ and a Groq API key.

```bash
python -m venv .venv
# Activate your virtual environment, then install dependencies:
pip install streamlit requests python-dotenv datasets pandas seqeval
```

Create a local `.env` file in the repository root:

```env
GROQ_API_KEY=your_groq_api_key
```

Launch the Streamlit web app:

```bash
streamlit run app.py
```

To reproduce the CoNLL-2003 evaluation pipeline:

```bash
python prepare_data.py
python evaluate.py
```
