# LSTM-Based Sentiment Analysis (Text Sequence Classification)

## 📌 Project Motivation (Why I chose this project)

Long Short-Term Memory (LSTM) networks are a special type of Recurrent Neural Network designed to handle sequence data and long-term dependencies.  
While many common LSTM examples focus on numerical time-series prediction (such as stock prices), this project explores a **different and more challenging application of LSTM: text sequence classification**.

The motivation behind this project was:
- To demonstrate LSTM’s ability to understand **context and order of words** in natural language
- To apply LSTM to **Natural Language Processing (NLP)** instead of numerical forecasting
- To work on a **classification problem** rather than regression
- To gain hands-on experience with real-world text data

This makes the project conceptually different from basic LSTM time-series implementations.

---

## 🎯 Problem Statement

To classify movie reviews as **Positive** or **Negative** based on their textual content using an LSTM neural network.

---

## 📂 Dataset Used

- **IMDB Movie Reviews Dataset**
- Provided directly by **Keras**
- Contains 50,000 labeled reviews:
  - 25,000 for training
  - 25,000 for testing
- Labels:
  - `1` → Positive review  
  - `0` → Negative review  

The dataset is automatically downloaded when the program is executed for the first time.

---

## 🧠 Why LSTM for Sentiment Analysis?

Traditional neural networks do not consider the order of words in a sentence.  
LSTM networks are suitable for text data because:
- They process data **sequentially**
- They maintain a memory of previous words using internal gates
- They handle long-term dependencies better than standard RNNs
- They reduce the vanishing gradient problem

This makes LSTM effective for understanding sentence-level sentiment.

---

## ⚙️ Methodology (How the project was implemented)

### 1️⃣ Data Preprocessing
- Reviews are converted into sequences of integers using a fixed vocabulary
- All sequences are padded to the same length for batch processing
- Only the most frequent words are considered to reduce noise

### 2️⃣ Model Architecture
The LSTM model consists of:
- **Embedding Layer**  
  Converts word indices into dense vector representations
- **LSTM Layer**  
  Learns temporal dependencies between words
- **Dropout Layer**  
  Prevents overfitting
- **Dense Output Layer**  
  Produces a binary sentiment prediction

### 3️⃣ Model Training
- Optimizer: Adam  
- Loss function: Binary Cross-Entropy  
- Metric: Accuracy  

The model is trained for multiple epochs until convergence.

### 4️⃣ Model Saving and Loading
- After training, the model is saved to disk
- During later runs, the trained model is loaded directly
- This avoids retraining and enables instant predictions

---

## 🧪 Testing and Evaluation

- The model achieves approximately **85% accuracy** on the test dataset
- Performance is visualized using:
  - Accuracy vs Epoch graph
  - Loss vs Epoch graph
- The model is also tested on **custom user-defined sentences**

---

## 📊 Observations and Limitations

- The model performs well on long reviews similar to the training data
- Predictions on very short sentences may sometimes be incorrect
- This is due to:
  - Limited context in short sentences
  - Vocabulary and preprocessing constraints
- These limitations are expected in sequence models trained on domain-specific datasets

---

## 🚀 How to Run the Project

### Install required libraries
```bash
pip install tensorflow matplotlib
