"""Two-input tokenization and labeled business CSV loading."""
import csv
import random

import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from transformers import AutoTokenizer

TOURISM_CATEGORIES = [
    "Coastal & Island", "Adventure & Nature", "Cultural & Heritage",
    "Theme Parks / Entertainment", "Urban & City", "Culinary & Gastronomy",
    "Accommodation & Staycation", "OUT_OF_SCOPE",
]
CATEGORY_TO_INDEX = {category: idx for idx, category in enumerate(TOURISM_CATEGORIES)}
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CSV_COLUMNS = {
    "name": "Business name",
    "type": "Business type",
    "location": "Location (city / municipality)",
    "services": "What products, activities, or services do you offer?",
    "experience": "What can guests actually experience during a visit?",
    "features": "What facilities, resources, or notable features do you have?",
    "split": "Testing or Only training",
}


def prepare_inputs(business_story, services):
    """Validate both inputs; accept offerings as text or a list of strings."""
    if not isinstance(business_story, str) or not business_story.strip():
        raise ValueError("business_story must be a nonempty string")
    if isinstance(services, list):
        if not services or any(not isinstance(s, str) or not s.strip() for s in services):
            raise ValueError("services must contain nonempty strings")
        services = ", ".join(s.strip() for s in services)
    if not isinstance(services, str) or not services.strip():
        raise ValueError("services must be nonempty text or a list of strings")
    return business_story.strip(), services.strip()


def tokenize_inputs(tokenizer, business_story, services, max_length=128):
    story, offerings = prepare_inputs(business_story, services)
    inputs = {}
    for field, text in (("story", story), ("services", offerings)):
        encoded = tokenizer(text, max_length=max_length, padding="max_length",
                            truncation=True, return_tensors="pt")
        for kind in ("input_ids", "attention_mask"):
            inputs[f"{field}_{kind}"] = encoded[kind]
    return inputs


def validate_labels(labels):
    if not isinstance(labels, list) or not labels:
        raise ValueError("Each business requires a nonempty list of reviewed labels")
    unknown = [label for label in labels if label not in CATEGORY_TO_INDEX]
    if unknown:
        raise ValueError(f"Unknown tourism labels: {unknown}")
    if "OUT_OF_SCOPE" in labels and len(set(labels)) > 1:
        raise ValueError("OUT_OF_SCOPE cannot be combined with tourism categories")
    return labels


def load_data_from_csv(csv_file_path, require_labels=True):
    """Build stories from survey fields without modifying the source CSV.

    Training accepts seven binary category columns (plus optional OUT_OF_SCOPE),
    or a labels column of semicolon-separated category names.
    require_labels=False supports input inspection only, not training.
    """
    records = []
    with open(csv_file_path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("CSV is empty")
        aliases = {"split": CSV_COLUMNS["split"], "Out of Scope": "OUT_OF_SCOPE"}
        reader.fieldnames = [aliases.get(" ".join(name.split()), " ".join(name.split()))
                             for name in reader.fieldnames]
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("CSV contains duplicate column names")
        required = set(CSV_COLUMNS.values())
        binary_labels = any(category in reader.fieldnames for category in TOURISM_CATEGORIES)
        if require_labels:
            if binary_labels:
                required.update(TOURISM_CATEGORIES[:-1])
                if "labels" in reader.fieldnames:
                    raise ValueError("Use binary category columns or labels, not both")
            else:
                required.add("labels")
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"CSV record {row_number}: extra fields; quote embedded commas")
            values = {key: (row.get(column) or "").strip() for key, column in CSV_COLUMNS.items()}
            if any(not value for value in values.values()):
                raise ValueError(f"CSV record {row_number}: business details and split must be nonempty")
            if values["split"] not in ("Only training", "Testing", "train", "val", "test", "excluded_duplicate"):
                raise ValueError(f"CSV record {row_number}: unknown split assignment")
            story = (
                f"{values['name']} is a/an {values['type']} located in {values['location']}. "
                f"We offer {values['services']}, where guests can {values['experience']}. "
                f"Our facilities and notable features include {values['features']}."
            )
            story, services = prepare_inputs(story, values["services"])
            record = {"row_id": row_number, "business_name": values["name"], "business_story": story,
                      "services": services, "split": values["split"]}
            if require_labels:
                if binary_labels:
                    labels = []
                    for category in TOURISM_CATEGORIES:
                        if category == "OUT_OF_SCOPE" and category not in reader.fieldnames:
                            continue
                        value = (row.get(category) or "").strip()
                        if value not in ("0", "1"):
                            raise ValueError(f"CSV record {row_number}: {category} must be 0 or 1")
                        if value == "1":
                            labels.append(category)
                else:
                    labels = [label.strip() for label in (row.get("labels") or "").split(";") if label.strip()]
                try:
                    record["labels"] = validate_labels(labels)
                except ValueError as error:
                    raise ValueError(f"CSV record {row_number}: {error}") from error
            records.append(record)
    if not records:
        raise ValueError("CSV contains no business records")
    return records


class TourismDataset(Dataset):
    def __init__(self, data_list, model_name=MODEL_NAME, max_length=128):
        self.data = data_list
        self.max_length = max_length
        self.num_classes = len(TOURISM_CATEGORIES)
        for item in data_list:
            prepare_inputs(item.get("business_story"), item.get("services"))
            validate_labels(item.get("labels"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def __len__(self):
        return len(self.data)

    def encode_labels(self, labels):
        encoded = torch.zeros(self.num_classes, dtype=torch.float32)
        for label in validate_labels(labels):
            encoded[CATEGORY_TO_INDEX[label]] = 1.0
        return encoded

    def __getitem__(self, idx):
        item = self.data[idx]
        encoded = tokenize_inputs(self.tokenizer, item["business_story"], item["services"], self.max_length)
        return {**{key: value.squeeze(0) for key, value in encoded.items()},
                "labels": self.encode_labels(item["labels"])}


def business_group(record):
    return " ".join(record["business_name"].casefold().split())


def business_groups(records):
    groups = {}
    for index, record in enumerate(records):
        groups.setdefault(business_group(record), []).append(index)
    return groups


class BusinessGroupSampler(Sampler):
    """Sample one description per business each epoch, with seeded variation."""
    def __init__(self, dataset, seed):
        self.groups = list(business_groups(dataset.data).values())
        self.random = random.Random(seed)
        for indices in self.groups:
            if any(set(dataset.data[i]["labels"]) != set(dataset.data[indices[0]]["labels"])
                   for i in indices):
                raise ValueError("Group-balanced training requires consistent labels within each business")

    def __len__(self):
        return len(self.groups)

    def __iter__(self):
        indices = [self.random.choice(group) for group in self.groups]
        self.random.shuffle(indices)
        return iter(indices)


def _multilabel_group_split(groups, validation_fraction=0.1, seed=42, attempts=2000):
    """Choose whole business groups whose label proportions best match development data."""
    keys = sorted(groups)
    validation_group_count = max(1, round(len(keys) * validation_fraction))
    if validation_group_count >= len(keys):
        raise ValueError("Not enough business groups for separate training and validation pools")

    def label_counts(selected_keys):
        counts = {label: 0 for label in TOURISM_CATEGORIES}
        for key in selected_keys:
            for row in groups[key]:
                for label in set(row["labels"]):
                    counts[label] += 1
        return counts

    totals = label_counts(keys)
    targets = {label: count * validation_fraction for label, count in totals.items()}
    eligible = [label for label, count in totals.items() if count >= 2]

    def score(selected_keys):
        counts = label_counts(selected_keys)
        proportional_error = sum(
            ((counts[label] - targets[label]) / max(targets[label], 1.0)) ** 2
            for label in TOURISM_CATEGORIES
        )
        missing_label_penalty = sum(counts[label] == 0 for label in eligible) * 10.0
        return missing_label_penalty + proportional_error

    rng = random.Random(seed)
    best = None
    best_score = float("inf")
    for _ in range(attempts):
        candidate = tuple(sorted(rng.sample(keys, validation_group_count)))
        candidate_score = score(candidate)
        if candidate_score < best_score or (candidate_score == best_score and candidate < best):
            best, best_score = candidate, candidate_score
    validation_keys = set(best)
    return [key for key in keys if key not in validation_keys], list(best)


def grouped_calibration_folds(records, fold_count=5, seed=42):
    """Assign whole business groups to approximately balanced held-out folds."""
    groups = {key: [records[i] for i in indices] for key, indices in business_groups(records).items()}
    if fold_count < 2 or len(groups) < fold_count:
        raise ValueError("Calibration requires at least one business group per fold")
    remaining = groups.copy()
    folds = []
    for fold_index in range(fold_count - 1):
        _, held_out = _multilabel_group_split(remaining, validation_fraction=1 / (fold_count - fold_index),
                                            seed=seed + fold_index, attempts=300)
        folds.append(set(held_out))
        for key in held_out:
            del remaining[key]
    folds.append(set(remaining))
    return folds


def split_records(records):
    """Reserve Testing rows; split legacy development businesses by all labels."""
    if any(row["split"] in ("train", "val", "test", "excluded_duplicate") for row in records):
        pools = {"train": [], "val": [], "test": []}
        assignments = {}
        for row in records:
            split = row["split"]
            if split == "excluded_duplicate":
                continue
            if split not in pools:
                raise ValueError("Do not mix explicit and legacy split formats")
            key = business_group(row)
            if key in assignments and assignments[key] != split:
                raise ValueError(f"Business appears in multiple splits: {row['business_name']}")
            assignments[key] = split
            pools[split].append(row)
        if not all(pools.values()):
            raise ValueError("Explicit splits require nonempty train, val, and test pools")
        return pools["train"], pools["val"], pools["test"]
    groups, assignments, test_data = {}, {}, []
    for item in records:
        key = business_group(item)
        split = item["split"]
        if key in assignments and assignments[key] != split:
            raise ValueError(f"Business appears in both training and testing: {item['business_name']}")
        assignments[key] = split
        if split == "Testing":
            test_data.append(item)
        elif split == "Only training":
            groups.setdefault(key, []).append(item)
        else:
            raise ValueError(f"Unknown split: {split}")
    if not groups or not test_data:
        raise ValueError("CSV must contain both Only training and Testing records")
    train_keys, val_keys = _multilabel_group_split(groups)
    return ([row for key in train_keys for row in groups[key]],
            [row for key in val_keys for row in groups[key]], test_data)


def get_stratified_dataloaders(csv_file_path, batch_size=16):
    train_data, val_data, test_data = split_records(load_data_from_csv(csv_file_path))
    return tuple(DataLoader(TourismDataset(data), batch_size=batch_size, shuffle=shuffle)
                 for data, shuffle in ((train_data, True), (val_data, False), (test_data, False)))
