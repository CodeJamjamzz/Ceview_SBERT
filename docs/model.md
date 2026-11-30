# Model Contract

## Identity
This is a multi-class tourism business classification model built using **PyTorch**. It is designed to analyze text provided by a user to classify a business into relevant tourism categories.

## Problem it Solves
It automates the categorization of tourism businesses based on their textual description, value proposition, and services. Since a business might offer services spanning multiple categories, it supports multi-label classification.

## Inputs
The model requires exactly two text inputs:
- **Business story** (`business_story`): Business name/type, location, core offerings, guest experience, and facilities or notable features.
- **Services/products** (`services`): A nonempty list of offerings or nonempty text. Some overlap with the story is expected.

Each input is tokenized separately with a 128-token limit, mean-pooled into 384 features, and concatenated into 768 classifier input features. Long inputs are truncated; keep stories and offerings concise. This is a two-embedding classifier, not two scalar input neurons. Architectures A through C freeze SBERT; D and E fine-tune only its final one or two transformer layers.

The CSV loader assembles stories from the survey columns and reads offerings from `What products, activities, or services do you offer?`. Website links and train/test markers never enter the model text. No separate UVP field is required.

## Outputs
The model outputs an array of 8 float values (scores from `0.0` to `1.0`), where each index precisely corresponds to one of the following 8 classes:

1. **Index 0: Coastal & Island** (Tourism centered around the ocean, beaches, islands, or marine activities)
2. **Index 1: Adventure & Nature** (Tourism centered around outdoor nature, exploration, physical activity, or adventure)
3. **Index 2: Cultural & Heritage** (Tourism centered around history, culture, traditions, religion, art, or heritage)
4. **Index 3: Theme Parks / Entertainment** (Purpose-built entertainment destinations focused on amusement, rides, games, or shows)
5. **Index 4: Urban & City** (Tourism centered around cities, modern urban environments, shopping, and city entertainment)
6. **Index 5: Culinary & Gastronomy** (Tourism centered around food, drinks, dining, local cuisine, or culinary experiences)
7. **Index 6: Accommodation & Staycation** (Tourism where lodging/staying at the property is the primary tourism product)
8. **Index 7: OUT_OF_SCOPE**: The business/destination does not meaningfully belong to any of the 7 categories.

*Multiple categories can be selected when their scores exceed a chosen threshold.*

## Architectures
All variants use two SBERT embeddings and `Linear(768, 256)`:
- A: ReLU, Dropout(0.3), Linear(256, 8); returns logits.
- B: GELU, Dropout(0.3), Linear(256, 8), Sigmoid.
- C: GELU, LayerNorm(256), Dropout(0.3), Linear(256, 8), Sigmoid.
- D: C-style head without Sigmoid; returns logits and fine-tunes the final SBERT transformer layer.
- E: C-style head without Sigmoid; returns logits and fine-tunes the final two SBERT transformer layers.
- F: Frozen SBERT with a learned element-wise gate between story and services embeddings, followed by the C-style head without Sigmoid. The gate learns how much each input should contribute for every embedding feature.

D, E, and F support the configurable experiment grid. All new variants preserve A, B, and C so previous checkpoints and comparisons remain reproducible.

Existing three-input checkpoints with 1,152 classifier input features are incompatible. Train a new classifier in Google Colab using the labeled two-input dataset. Keep the eight category indices unchanged.

## Interpreting Confidence
- The scores (0-1) indicate the model's confidence that the business belongs to a category.
- **High confidence â‰  High correctness**: A high score means the text strongly matches patterns for that category, but it could still be a false positive (e.g., a restaurant that mentions a "stay" might be misclassified as a hotel).
- The `OUT_OF_SCOPE` class helps filter out irrelevant queries.
