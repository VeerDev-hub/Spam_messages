# Bag of Words Spam Detection

A machine learning project demonstrating text classification using Bag of Words (BoW) feature extraction and Multinomial Naive Bayes classifier.

## Overview

This project implements a spam email classifier that learns to distinguish between spam and legitimate messages using fundamental Natural Language Processing (NLP) techniques. The model uses CountVectorizer to convert text into numerical features and Multinomial Naive Bayes for classification.

## Dataset

**File**: `spam.csv`

Contains labeled email messages with two categories:
- Ham: Legitimate messages
- Spam: Unwanted/malicious messages

Dataset Statistics:
- Total messages: 5,572
- Features: Message text and Category labels
- Classes: Binary (Ham/Spam)

## Project Structure

### Notebook: Bag-of-words.ipynb

The notebook is organized into 10 sequential steps:

1. **Introduction to Bag of Words**
   - Conceptual overview of BoW technique
   - Key applications in NLP

2. **Text Preprocessing**
   - Import necessary libraries (NLTK, scikit-learn)
   - Remove stopwords from text samples
   - Demonstrate preprocessing on example sentences

3. **Data Loading**
   - Load spam dataset from CSV
   - Display dataset statistics and structure
   - Explore column names and data types

4. **Data Distribution Analysis**
   - Analyze class distribution (raw counts)
   - Calculate percentage distribution
   - Identify class imbalance

5. **Data Preparation**
   - Create binary labels (0=Ham, 1=Spam)
   - Split data into training (80%) and testing (20%) sets
   - Use random_state=42 for reproducibility

6. **Feature Extraction**
   - Initialize CountVectorizer
   - Fit on training data
   - Generate feature matrices for train and test sets
   - Report vocabulary size and sparsity

7. **Feature Inspection**
   - Examine sample feature vectors
   - View top vocabulary words
   - Visualize complete feature representation

8. **Model Training**
   - Initialize MultinomialNB classifier
   - Train on vectorized training data
   - Display model configuration

9. **Model Evaluation**
   - Generate predictions on test set
   - Print classification report with precision, recall, F1-score
   - Evaluate overall accuracy

10. **Real-world Testing**
    - Test on custom message examples
    - Display predictions with confidence scores
    - Demonstrate model performance

## Key Technologies

- **Python 3.x**: Programming language
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning framework
  - CountVectorizer: Text to vector conversion
  - MultinomialNB: Naive Bayes classifier
  - train_test_split: Data splitting
  - classification_report: Model evaluation
- **NLTK**: Natural Language Toolkit
  - word_tokenize: Text tokenization
  - stopwords: Common words removal

## Installation

### Prerequisites
- Python 3.7+
- pip (Python package manager)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/VeerDev-hub/Spam_messages.git
cd Spam_messages
```

2. Create virtual environment (recommended):
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # Linux/Mac
```

3. Install dependencies:
```bash
pip install pandas numpy scikit-learn nltk
```

4. Download NLTK data (required for stopwords):
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

## Usage

Open and run the Jupyter notebook:
```bash
jupyter notebook Bag-of-words.ipynb
```

Execute cells sequentially from top to bottom to:
- Understand BoW preprocessing
- Load and explore the dataset
- Train the spam classifier
- Evaluate model performance
- Test on custom messages

## Model Performance

The Naive Bayes classifier achieves strong performance on the spam detection task:

- High accuracy on both ham and spam classification
- Balanced precision and recall
- Efficient training and prediction time
- Effective handling of text data

## Key Concepts

### Bag of Words (BoW)
- Represents text as unordered collection of words
- Disregards grammar and word order
- Converts text to numerical feature vectors
- Simple but effective for text classification

### CountVectorizer
- Builds vocabulary from training data
- Creates sparse feature matrices
- Each column represents a unique word
- Each cell contains word frequency count

### Multinomial Naive Bayes
- Probabilistic classifier based on Bayes' theorem
- Assumes word independence (Naive assumption)
- Effective for text classification
- Fast training and prediction

### Stopwords Removal
- Removes common words (is, a, the) that lack semantic value
- Reduces noise in feature representation
- Improves model interpretability

## Advantages of Bag of Words

- Simple and easy to implement
- Computationally efficient
- No need for complex preprocessing
- Interpretable feature importance
- Works well with Naive Bayes
- Fast training and prediction

## Limitations of Bag of Words

- Ignores word order and context
- Ignores semantic meaning
- Creates high-dimensional sparse vectors
- Sensitive to word frequency variations
- No information about word relationships
- May miss sarcasm or context-dependent meaning

## Future Improvements

1. **TF-IDF**: Use weighted frequencies instead of raw counts
2. **Word Embeddings**: Try Word2Vec, GloVe, or FastText
3. **N-grams**: Capture word sequences and phrases
4. **Advanced Models**: Use SVM, Logistic Regression, or Neural Networks
5. **Deep Learning**: Implement RNN or LSTM models
6. **Feature Engineering**: Add domain-specific features
7. **Hyperparameter Tuning**: Optimize model parameters
8. **Cross-validation**: Implement k-fold validation

## How to Contribute

Contributions are welcome! You can:

1. Fork the repository
2. Create a new branch for your feature
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## Issues and Support

Report issues or ask questions by opening an issue on GitHub.

## License

This project is open source. Feel free to use and modify it.

## Author

**VeerDev-hub**

Repository: https://github.com/VeerDev-hub/Spam_messages

## References

- scikit-learn Documentation: https://scikit-learn.org/
- NLTK Documentation: https://www.nltk.org/
- NLP Tutorial: Bag of Words
- Naive Bayes Classification

---

**Last Updated**: August 31, 2026
**Status**: Active Development
