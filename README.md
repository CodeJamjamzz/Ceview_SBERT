# Ceview_SBERT Tourism Classification Model

This project contains the source code, training notebooks, and documentation for a multi-class tourism business classification model.

## Overview
The model is built using **PyTorch** and takes a business story and a services/products list, and predicts which of the 7 tourism categories the business falls into. It supports multi-label classification using a threshold.

## Getting Started
See `docs/model.md` for the core model contract.
See `docs/training.md` for how to train the model using Google Colab and details on **dataset preparation and class imbalance strategies**.

The active dataset is `dataset/Business Classification Data.csv`. The dataset includes eight binary category columns, including Out of Scope, and explicit train/val/test assignments. The loader excludes duplicate-marked rows. The Colab notebook uses a two-input, 768-feature classifier with a configurable 256-unit head, dropout 0.3, and weight decay 0.01. See docs/training.md for dataset provenance, threshold settings, and checkpoint loading.
