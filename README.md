# SentBert

3-class sentiment classifier (`negative`, `neutral`, `positive`) built around a PyTorch `state_dict` (`model.pth`) exported from [`finiteautomata/bertweet-base-sentiment-analysis`](https://huggingface.co/finiteautomata/bertweet-base-sentiment-analysis) and loaded directly into Hugging Face `RobertaForSequenceClassification` with the [`vinai/bertweet-base`](https://huggingface.co/vinai/bertweet-base) tokenizer.

## Repository Structure

| File | Purpose |
|---|---|
| `bert.py` | Loads `finiteautomata/bertweet-base-sentiment-analysis`, saves `model.state_dict()` to `model.pth`, and runs a sample `text-classification` pipeline prediction (`"This is Rubbish"`). |
| `configurations.py` | Tokenizer source configuration (`USERNAME = "vinai"`, `MODEL_REPO = "bertweet-base"`). |
| `usage.py` | Instantiates `RobertaForSequenceClassification` with the 3-label `RobertaConfig`, loads `model.pth` weights (`weights_only=True`), and exposes `predict_label(input_text)`. |

## Setup

```bash
pip install torch transformers huggingface_hub
```

Get `model.pth` in one of two ways:

1. **Generate locally** from Hugging Face via [`bert.py`](bert.py):
   ```bash
   python bert.py
   ```
2. **Download the saved weights** from Hugging Face (`deep1024/Roberta-GPT` or `deep1024/Hackathon-Roberta-GPT`):
   ```python
   from huggingface_hub import hf_hub_download
   import shutil

   path = hf_hub_download(repo_id="deep1024/Roberta-GPT", filename="model.pth")
   shutil.copy(path, "model.pth")
   ```

## Usage

Run inference using `predict_label` from [`usage.py`](usage.py):

```python
from usage import predict_label

print(predict_label("This is Rubbish"))  # -> "negative"
print(predict_label("Everything went smoothly!"))  # -> "positive"
```

### Model Configuration (`usage.py`)

- **Architecture:** `RobertaForSequenceClassification` (`vocab_size=64001`, `hidden_size=768`, `num_hidden_layers=12`, `num_attention_heads=12`, `intermediate_size=3072`, `max_position_embeddings=130`, `type_vocab_size=1`)
- **Tokenizer:** `vinai/bertweet-base`
- **Labels:** `{0: "negative", 1: "neutral", 2: "positive"}`

## Pretrained Weights & Links

- **Hugging Face (latest):** [deep1024/Roberta-GPT](https://huggingface.co/deep1024/Roberta-GPT)
- **Hugging Face (hackathon mirror):** [deep1024/Hackathon-Roberta-GPT](https://huggingface.co/deep1024/Hackathon-Roberta-GPT)
- **Source weights & tokenizer:** [`finiteautomata/bertweet-base-sentiment-analysis`](https://huggingface.co/finiteautomata/bertweet-base-sentiment-analysis), [`vinai/bertweet-base`](https://huggingface.co/vinai/bertweet-base)

## License

MIT
