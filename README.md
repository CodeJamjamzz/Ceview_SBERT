# Ceview_SBERT Tourism Classification Model

This project contains the source code, training notebooks, and documentation for a multi-class tourism business classification model.

## Overview
The model is built using **PyTorch** and takes a business story and a services/products list, and predicts which of the 7 tourism categories the business falls into. It supports multi-label classification using a threshold.

## Getting Started
See `docs/model.md` for the core model contract.
See `docs/training.md` for how to train the model using Google Colab and details on **dataset preparation and class imbalance strategies**.

The active dataset is `dataset/tourism-classification-enhanced-balanced-v3.csv`. The dataset includes eight binary category columns, explicit train/val/test assignments, and duplicate exclusions. The Colab notebook uses two SBERT embeddings and defaults to the Version 3 targeted experiments, including group-balanced training, category-specific loss weighting, threshold calibration, and multi-seed champion selection. See [the training guide](docs/training.md#version-3-colab-workflow) for settings and the experiment procedure.
