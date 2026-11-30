# Integration Contract

## Inputs and outputs
The backend supplies two required fields: `business_story` and `services`. Services accepts a nonempty list of nonempty strings or a nonempty string. The shared tokenizer validates both inputs, pads/truncates each to 128 tokens, and supplies story/services token IDs and attention masks to the model.

```json
{
  "business_story": "Our seaside resort offers overnight stays, kayak rentals and guided island tours.",
  "services": ["Room accommodation", "Kayak rentals", "Guided island tours"]
}
```

The model returns eight outputs in the order specified in `docs/model.md`. Architectures A, D, E, and F return logits; B and C return probabilities. `predict_business` applies sigmoid to logits and returns `scores` plus `categories` whose scores exceed their thresholds. Scores do not guarantee correctness.

Pass either one global threshold, an eight-value list in category order, or a dictionary keyed by category name. For a trained checkpoint, use `config["category_thresholds"]` when present; otherwise use `config["threshold"]`. Never retune thresholds using production or test examples.

## Loading and prediction
Use the matching architecture and newly trained two-input checkpoint. Old three-input checkpoints cannot load into the 768-feature classifier. Load the model and tokenizer once at backend startup.

```python
import json
import torch
from transformers import AutoTokenizer
from model.model import get_model
from model.preprocessing import MODEL_NAME
from model.inference import predict_business

with open("results.json", encoding="utf-8") as handle:
    config = json.load(handle)["config"]
model = get_model(architecture=config["architecture_type"],
                  hidden_size=config["hidden_size"], dropout=config["dropout"])
model.load_state_dict(torch.load("best_model.pth", map_location="cpu", weights_only=True))
model.eval()
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
result = predict_business(
    model, tokenizer,
    business_story="Our seaside resort offers overnight stays and kayak rentals.",
    services=["Room accommodation", "Kayak rentals"],
    threshold=config.get("category_thresholds") or config["threshold"],
)
```

The backend should handle input validation errors as invalid requests. It uses frozen exported weights for prediction; training takes place only in Colab. Training and inference share `tokenize_inputs` so they use the same field ordering and tokenization.
