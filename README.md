
# Protein Secondary Structure Prediction

A Deep Learning model to predict Protein Secondary Structures (8-class and 3-class) from Amino Acid sequences. This project utilizes a hybrid architecture combining **1D-CNNs** with **BiLSTM** layers and **Squeeze-and-Excitation (SE) Attention** mechanisms.

## Project Overview

Protein secondary structure prediction is a fundamental problem in bioinformatics. This model takes a primary amino acid sequence as input and predicts:
*   **SST8**: 8-state secondary structure components (e.g., Alpha Helix, Beta Bridge, etc.).
*   **SST3**: Simplified 3-state components (Helix, Sheet, Coil).

## Architecture

The model uses a **Seq2Seq** approach with the following key components:
*   **Embedding Layer**: Learned embeddings for amino acids.
*   **Hybrid Encoder**:
    *   **CNN Block**: 1D Convolutional layers to capture local spatial motifs, enhanced with **Squeeze-and-Excitation** blocks for channel-wise attention.
    *   **BiLSTM**: Bidirectional LSTM layers to capture long-range dependencies in the sequence.
*   **Dual Heads**: Separate classification heads for 8-class (SST8) and 3-class (SST3) prediction.

## Tech Stack

*   **Python**
*   **PyTorch** & **PyTorch Lightning**
*   **Pandas** & **NumPy** for data handling
*   **Scikit-learn** for metrics and splitting
*   **Gradio** for interactive demo

## Usage

### Training
```bash
python train.py
```

### Configuration
Adjust hyperparameters in `src/config.py`.

## Data
The model expects a CSV file with `seq`, `sst8`, and `sst3` columns.

## Project Structure
This repository demonstrates a production-ready Machine Learning project structure:

*   **`src/`**: Contains modularized code for the Model, Dataset, and Configuration. This represents the "Engineering" side of the project.
*   **`notebooks/`**: Contains the original Jupyter Notebook (`research_analysis.ipynb`) used for Exploratory Data Analysis (EDA), visualization of amino acid distributions, and initial prototyping.
*   **`train.py`**: The entry point for training the model using the modules.

This structure allows for easy reproducibility and scalability, distinguishing it from simple notebook-only projects.
