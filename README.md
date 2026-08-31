# NLP Text Classification Projects

A comprehensive collection of machine learning projects demonstrating different text classification techniques using Natural Language Processing (NLP).

## Overview

This repository contains multiple NLP projects that showcase different feature extraction and classification approaches:

1. **Bag of Words (BoW) Spam Detection**: Binary classification using word frequency counts
2. **TF-IDF Product Classification**: Multi-class classification using term importance weighting

Both projects implement practical text classification pipelines with data preprocessing, feature extraction, model training, and evaluation.

## Datasets

### Project 1: Spam Detection
**File**: `spam.csv`

Contains labeled email messages with two categories:
- Ham: Legitimate messages
- Spam: Unwanted/malicious messages

Statistics:
- Total messages: 5,572
- Classes: Binary (Ham/Spam)
- Features: Message text and Category labels

### Project 2: Product Classification
**File**: `Ecommerce_data.csv`

Contains e-commerce product descriptions with category labels:
- Household: Home and household items
- Electronics: Electronic devices and gadgets
- Clothing & Accessories: Fashion and apparel
- Books: Literary and educational materials

Statistics:
- Total products: Multiple records
- Classes: 4 categories (multi-class)
- Features: Product descriptions and labels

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

### Notebook: TF_IDF.ipynb

TF-IDF (Term Frequency-Inverse Document Frequency) is an advanced feature extraction technique that weights terms by their importance. This notebook demonstrates multi-class product classification.

The notebook is organized into 11 sequential steps:

1. **Introduction to TF-IDF**
   - Conceptual overview of TF-IDF technique
   - Core concepts: Term Frequency and Inverse Document Frequency
   - Advantages over Bag of Words

2. **Sample Documents Setup**
   - Import required libraries
   - Create corpus of example documents
   - Display documents for demonstration

3. **TF-IDF Vectorizer Initialization**
   - Initialize TfidfVectorizer
   - Fit vectorizer on example corpus
   - Display matrix dimensions and sparsity

4. **Vocabulary Inspection**
   - Examine vocabulary built from corpus
   - Display term-to-index mapping
   - Show total unique terms

5. **IDF Score Analysis**
   - Calculate and display IDF scores
   - Interpret term rarity measures
   - Explain scoring mechanism

6. **TF-IDF Matrix Visualization**
   - Display complete TF-IDF matrix
   - Show numerical representations
   - Explain row-column meaning

7. **E-commerce Dataset Loading**
   - Load product description dataset
   - Display dataset statistics
   - Analyze class distribution

8. **Data Preparation**
   - Map categorical labels to numerical values
   - Split data into training (80%) and testing (20%)
   - Display split sizes

9. **TF-IDF Feature Extraction**
   - Initialize TfidfVectorizer for project data
   - Fit on training data
   - Transform train and test sets
   - Report vocabulary and sparsity metrics

10. **Model Training**
    - Initialize Decision Tree Classifier
    - Train on TF-IDF features
    - Display model configuration and classes

11. **Model Evaluation**
    - Generate predictions on test set
    - Print classification report with metrics
    - Display precision, recall, and F1-score

12. **Real-world Testing**
    - Test on custom product descriptions
    - Show predictions and confidence scores
    - Demonstrate multi-class classification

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

### Project 1: Bag of Words Spam Detection

Open and run the notebook:
```bash
jupyter notebook Bag-of-words.ipynb
```

Execute cells sequentially to:
- Understand BoW preprocessing and feature extraction
- Load and explore the spam dataset
- Train the Naive Bayes spam classifier
- Evaluate model performance
- Test on custom email messages

### Project 2: TF-IDF Product Classification

Open and run the notebook:
```bash
jupyter notebook TF_IDF.ipynb
```

Execute cells sequentially to:
- Learn TF-IDF concept with example documents
- Analyze IDF scores and term importance
- Load and explore the e-commerce dataset
- Train the Decision Tree classifier
- Evaluate multi-class classification performance
- Test on custom product descriptions

## Running Both Projects

To run both projects in sequence:
```bash
jupyter notebook
# Open Bag-of-words.ipynb first
# Then run TF_IDF.ipynb
```

This allows you to compare the two feature extraction techniques on different classification problems.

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
- Uses raw word frequency counts

### CountVectorizer
- Builds vocabulary from training data
- Creates sparse feature matrices
- Each column represents a unique word
- Each cell contains word frequency count
- No weighting of term importance

### TF-IDF (Term Frequency-Inverse Document Frequency)
- Weights terms by their importance in a document relative to all documents
- Formula: TF-IDF(t,d) = TF(t,d) * IDF(t)
- Term Frequency: Frequency of term in document
- Inverse Document Frequency: Rarity of term across all documents
- Improves upon Bag of Words by handling term importance
- Reduces impact of common words appearing in many documents

### TfidfVectorizer
- Automated TF-IDF computation
- Combines tokenization, vocabulary building, and TF-IDF calculation
- Produces sparse matrices for efficient computation
- Supports various preprocessing options

### Multinomial Naive Bayes
- Probabilistic classifier based on Bayes' theorem
- Assumes word independence (Naive assumption)
- Effective for text classification tasks
- Fast training and prediction
- Works well with both BoW and TF-IDF

### Decision Tree Classifier
- Tree-based classification algorithm
- Makes sequential decisions based on feature values
- Handles multi-class classification naturally
- Interpretable decision boundaries
- No need for feature scaling

### Stopwords Removal
- Removes common words (is, a, the) that lack semantic value
- Reduces noise in feature representation
- Improves model interpretability
- Decreases feature dimensionality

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

## Comparison: BoW vs TF-IDF

| Aspect | Bag of Words | TF-IDF |
|--------|-------------|--------|
| Feature Weighting | Raw counts | Term importance weighted |
| Common Words | Equal importance | Reduced importance |
| Rare Words | Equal importance | Increased importance |
| Dimensionality | Same as BoW | Same or reduced |
| Training Time | Fast | Slightly slower |
| Classification Accuracy | Good | Generally better |
| Use Case | Simple problems | Complex problems |
| Implementation | Simple | More complex |

TF-IDF typically outperforms Bag of Words on classification tasks because it better captures term importance. However, BoW remains useful for its simplicity and interpretability.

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

## Advantages of TF-IDF

- Weights terms by importance (frequency and rarity)
- Reduces impact of common words across documents
- Better representation of document content
- Improved classification accuracy compared to BoW
- Handles term frequency variations effectively
- Standard approach in information retrieval

## Limitations of TF-IDF

- Ignores word order and context
- Ignores semantic meaning
- Creates high-dimensional sparse vectors
- Sensitive to document length variations
- May not capture word synonyms
- Computationally more expensive than BoW

## Future Improvements

1. **Word Embeddings**: Try Word2Vec, GloVe, or FastText for semantic understanding
2. **N-grams**: Capture word sequences and phrases
3. **Advanced Models**: Use SVM, Random Forest, or Neural Networks
4. **Deep Learning**: Implement RNN or LSTM models
5. **Feature Engineering**: Add domain-specific features
6. **Hyperparameter Tuning**: Optimize model parameters
7. **Cross-validation**: Implement k-fold validation for robust evaluation
8. **Ensemble Methods**: Combine multiple classifiers
9. **Text Preprocessing**: Apply lemmatization and stemming
10. **Dimensionality Reduction**: Use PCA or truncated SVD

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

**Repository**: https://github.com/VeerDev-hub/Spam_messages

**Status**: Active Development

**Last Updated**: August 31, 2026

**Notebooks**: 
- Bag-of-words.ipynb (Binary classification with BoW)
- TF_IDF.ipynb (Multi-class classification with TF-IDF)

**Datasets**:
- spam.csv (5,572 email messages)
- Ecommerce_data.csv (Product descriptions)

**All projects implemented without external ML frameworks beyond scikit-learn, demonstrating fundamental NLP concepts with professional code organization and comprehensive documentation.**
