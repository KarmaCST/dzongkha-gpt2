# Dzongkha GPT-2: Dzongkha Next Word Prediction

This repository contains the training code, model configurations, tokenization pipeline, and benchmark logs for training GPT-2 language models tailored specifically for **Dzongkha** (`dz`) Next Word/Phrase Prediction. The suite spans configurations from `tiny` to `xl`, trained on a dedicated Dzongkha text corpus using custom tokenization.

<img width="800" height="437" alt="gpt2DzoNext" src="https://github.com/user-attachments/assets/6010c5a0-b827-4d10-9f50-59fb18d73522" />


---

## 📊 Dataset & Model Downloads

Due to GitHub file size limitations, datasets and complete model weights are hosted externally on **Zenodo** and **Hugging Face**:

| Resource / Model | Description / Architecture | Host Platform | Link |
| :--- | :--- | :--- | :--- |
| **Dzongkha Corpus** | Processed `data.jsonl` training dataset | Zenodo | [Download Dataset](https://doi.org/10.5281/zenodo.21946884) |
| **All Model Checkpoints** | Complete suite (Tiny, Small, Medium, Large, XL) | Zenodo | [Download Checkpoints](https://doi.org/10.5281/zenodo.21912261) |
| **GPT-2 Large Model** | ~774M Parameter Causal Model | Hugging Face | [Hugging Face Hub](https://huggingface.co/KarmaCST/dzongkha_nextword_gpt2) |

---

## 📁 Repository Structure

```text
dzongkha-gpt2/
├── configs/               # Pre-configured model settings (tiny, small, medium, large, xl)
├── data_prep/             # Analytics & preprocessing notebooks
├── logs/                  # Training metrics & evaluation CSVs
├── src/                   # Multi-GPU training scripts (train_gpu0.py, train_gpu1.py)
├── tokenizer/             # Dzongkha Unigram SentencePiece model (32,000 vocab)
└── README.md              # Project documentation
