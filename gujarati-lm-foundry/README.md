# Gujarati LM Foundry

This repository contains a complete, production-ready Python project for pre-training a Transformer-based language model for the Gujarati language from scratch. The project is designed to be well-structured, easy to run, and scalable, providing a solid foundation for building advanced NLP applications.

## Project Structure

```
gujarati-lm-foundry/
├── .gitignore
├── README.md
├── requirements.txt
├── config.py
├── data/
│   └── .gitkeep
├── notebooks/
│   └── 01_Run_Full_Pipeline.ipynb
└── src/
    ├── __init__.py
    ├── data_preprocessor.py
    ├── tokenizer_trainer.py
    ├── model_architecture.py
    ├── dataset.py
    ├── train.py
    └── inference.py
```

## Getting Started

Follow these steps to set up your environment and run the full pipeline.

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/gujarati-lm-foundry.git
cd gujarati-lm-foundry
```

### 2. Set Up the Environment

It is recommended to use a virtual environment to manage the project's dependencies.

```bash
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\\Scripts\\activate`
```

### 3. Install Dependencies

Install all the necessary libraries using the `requirements.txt` file.

```bash
pip install -r requirements.txt
```

### 4. Run the Pipeline

The easiest way to run the entire pipeline is by using the provided Jupyter notebook.

1.  **Start Jupyter Notebook:**
    ```bash
    jupyter notebook
    ```
2.  **Open the Notebook:**
    Navigate to `notebooks/01_Run_Full_Pipeline.ipynb` in the Jupyter interface.

3.  **Run the Cells:**
    Execute the cells in the notebook sequentially. The notebook is well-documented and will guide you through each step of the process:
    *   **Data Preprocessing:** Downloads and cleans the training data.
    *   **Tokenizer Training:** Trains a SentencePiece tokenizer.
    *   **Model Training:** Trains the Transformer model.
    *   **Inference:** Demonstrates how to generate text with the trained model.

## How It Works

### `config.py`

This file contains all the hyperparameters and settings for the project, making it easy to experiment with different configurations.

### `src/` Directory

*   **`data_preprocessor.py`**: Downloads the dataset, cleans the text, and saves a consolidated corpus.
*   **`tokenizer_trainer.py`**: Trains a BPE tokenizer on the cleaned corpus.
*   **`model_architecture.py`**: Defines the decoder-only Transformer model.
*   **`dataset.py`**: Creates a PyTorch Dataset for loading the data.
*   **`train.py`**: The main training script, with support for mixed-precision and gradient accumulation.
*   **`inference.py`**: A script for generating text from a trained model.

This project provides a solid foundation for pre-training Gujarati language models. You can easily adapt it to use your own datasets, experiment with different model architectures, and fine-tune the trained models for a variety of downstream tasks.
