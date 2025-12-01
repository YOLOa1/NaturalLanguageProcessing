# NLP Sarcasm Detection Project

This project explores Natural Language Processing (NLP) techniques for sarcasm detection using the Sarcasm dataset. The project is implemented in a Jupyter Notebook (`NLP.ipynb`) and covers various stages of an NLP pipeline, from data preprocessing to model building and evaluation.

## Project Overview

The notebook demonstrates the following key steps:

1.  **Basic NLP Concepts**:
    *   Introduction to Tokenization and Padding using TensorFlow/Keras.
    *   Simple sentiment analysis example on a small custom dataset.

2.  **Data Loading and Preprocessing**:
    *   Downloading the Sarcasm dataset (`sarcasm.json`).
    *   Cleaning text by removing English stopwords using NLTK.
    *   Tokenizing headlines and converting them into integer sequences.
    *   Padding sequences to ensure uniform length for model input.
    *   Splitting data into training and testing sets.

3.  **Model Building and Evaluation**:
    The project implements and compares four different models for binary classification (Sarcastic vs. Not Sarcastic):

    *   **Logistic Regression**: A baseline machine learning model using Scikit-learn.
        *   Evaluated using Accuracy, Precision, Recall, and F1-score.
    *   **Deep Learning Models (Keras)**:
        *   **Embedding Model**: A simple neural network using an `Embedding` layer followed by `GlobalAveragePooling1D` and `Dense` layers.
        *   **LSTM Model**: A Recurrent Neural Network (RNN) using an `LSTM` (Long Short-Term Memory) layer to capture sequential dependencies.
        *   **GRU Model**: An RNN using a `GRU` (Gated Recurrent Unit) layer, a more efficient variant of LSTM.

4.  **Visualization**:
    *   Plotting training and validation Loss and Accuracy curves for the Deep Learning models to analyze performance and check for overfitting/underfitting.

## Dependencies

The project requires the following Python libraries:

*   `tensorflow` / `keras`
*   `pandas`
*   `numpy`
*   `scikit-learn`
*   `nltk`
*   `matplotlib`
*   `gdown` (for downloading the dataset)

## How to Run

1.  Open the `NLP.ipynb` notebook in Jupyter or VS Code.
2.  Ensure all dependencies are installed.
3.  Run the cells sequentially to execute the code.
    *   The notebook will automatically download the necessary dataset and NLTK resources (stopwords).

## Results

The notebook provides a comparative analysis of the models. You can observe the performance improvements (or trade-offs) when moving from a simple Logistic Regression model to more complex Deep Learning architectures like LSTM and GRU, which are designed to handle sequential text data effectively.
