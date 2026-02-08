# ================================
# Sentiment Analysis using LSTM
# ================================

from tensorflow import keras
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
import matplotlib.pyplot as plt
import numpy as np
import re
import os

# ================================
# CONFIGURATION: Set to True to skip training and load saved model
# ================================
USE_SAVED_MODEL = True  # Change to True after first training to skip retraining
MODEL_PATH = "sentiment_lstm_model.h5"

# -------------------------------
# 1. Load Dataset
# -------------------------------
# num_words = 10,000 means we keep only the top 10k most frequent words
vocab_size = 10000

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=vocab_size)

# Get word index for text encoding
word_index = imdb.get_word_index()
# Reverse word index: map indices to words
reverse_word_index = {value + 3: key for key, value in word_index.items()}
reverse_word_index[0] = "<PAD>"
reverse_word_index[1] = "<START>"
reverse_word_index[2] = "<UNK>"

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# -------------------------------
# 2. Pad Sequences
# -------------------------------
# LSTM needs same-length sequences
max_length = 200

X_train = pad_sequences(X_train, maxlen=max_length)
X_test = pad_sequences(X_test, maxlen=max_length)

# -------------------------------
# 3. Load or Build Model
# -------------------------------
if USE_SAVED_MODEL and os.path.exists(MODEL_PATH):
    # Load saved model (NO TRAINING - INSTANT!)
    print("\n" + "="*50)
    print("Loading saved model...")
    print("="*50)
    model = load_model(MODEL_PATH)
    print("[SUCCESS] Model loaded successfully!")
    print("Skipping training - ready for instant predictions!\n")
    history = None  # No history when loading model
else:
    # Build and train new model
    print("\n" + "="*50)
    print("Building and Training New Model")
    print("="*50 + "\n")
    
    # Build LSTM Model
    model = Sequential()

    # Embedding layer: converts word indices to dense vectors
    model.add(Embedding(input_dim=vocab_size, output_dim=128, input_length=max_length))

    # LSTM layer
    model.add(LSTM(64, return_sequences=False))

    # Dropout to reduce overfitting
    model.add(Dropout(0.5))

    # Output layer (binary classification)
    model.add(Dense(1, activation='sigmoid'))

    model.summary()

    # -------------------------------
    # 4. Compile the Model
    # -------------------------------
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    # -------------------------------
    # 5. Train the Model
    # -------------------------------
    print("\nStarting training...")
    history = model.fit(
        X_train,
        y_train,
        epochs=5,
        batch_size=64,
        validation_split=0.2
    )

    # -------------------------------
    # 6. Evaluate the Model
    # -------------------------------
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {test_accuracy:.4f}")

    # -------------------------------
    # 7. Save the Model
    # -------------------------------
    model.save(MODEL_PATH)
    print(f"[SUCCESS] Model saved to {MODEL_PATH}")
    print("[TIP] Set USE_SAVED_MODEL = True to skip training next time!\n")

    # -------------------------------
    # 8. Plot Training Results
    # -------------------------------
    plt.figure(figsize=(12, 5))

    # Accuracy plot
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title("Accuracy")
    plt.legend()

    # Loss plot
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title("Loss")
    plt.legend()

    plt.show()

# -------------------------------
# 9. Text Encoding Function
# -------------------------------
def encode_text(text, word_index, vocab_size, max_length):
    """
    Convert text to sequence of word indices
    IMDB encoding: word_index maps words to ranks (1 = most frequent)
    When loading with num_words, words ranked 1-num_words are kept
    In sequences: 0=PAD, 1=START, 2=UNK, 3+ = actual words
    So word_index[word] + 2 gives the correct index (if word is in top vocab_size)
    """
    # Convert to lowercase and split into words
    words = re.sub(r'[^\w\s]', '', text.lower()).split()
    
    # Convert words to indices
    encoded = []
    for word in words:
        # Get rank from word_index (1 = most frequent)
        rank = word_index.get(word, 0)  # 0 if word not found
        # If word is in top vocab_size words, use rank + 2 (accounting for START=1, UNK=2)
        # Otherwise, use 2 for UNK
        if 0 < rank <= vocab_size:
            encoded.append(rank + 2)  # +2 for START and UNK tokens
        else:
            encoded.append(2)  # UNK token
    
    # Pad or truncate to max_length
    if len(encoded) > max_length:
        encoded = encoded[:max_length]
    else:
        encoded = [0] * (max_length - len(encoded)) + encoded
    
    return np.array([encoded])

# -------------------------------
# 10. Prediction Function
# -------------------------------
def predict_sentiment(text, model, word_index, vocab_size, max_length):
    """
    Predict sentiment of a text (0 = negative, 1 = positive)
    """
    # Encode the text
    encoded_text = encode_text(text, word_index, vocab_size, max_length)
    
    # Make prediction
    prediction = model.predict(encoded_text, verbose=0)[0][0]
    
    # Return sentiment and confidence
    sentiment = "Positive" if prediction > 0.5 else "Negative"
    confidence = prediction if prediction > 0.5 else 1 - prediction
    
    return sentiment, confidence, prediction

# -------------------------------
# 11. Quick Test with Two Sentences
# -------------------------------
print("\n" + "="*50)
print("Quick Test - Two Sample Sentences")
print("="*50 + "\n")

test_sentence_1 = "This movie was amazing and I loved every moment"
test_sentence_2 = "The film was boring and a complete waste of time"

pred1 = model.predict(encode_text(test_sentence_1, word_index, vocab_size, max_length), verbose=0)[0][0]
pred2 = model.predict(encode_text(test_sentence_2, word_index, vocab_size, max_length), verbose=0)[0][0]

print("Sentence:", test_sentence_1)
print("Prediction score:", pred1)
print("Sentiment:", "Positive" if pred1 > 0.5 else "Negative")

print("\nSentence:", test_sentence_2)
print("Prediction score:", pred2)
print("Sentiment:", "Positive" if pred2 > 0.5 else "Negative")

# -------------------------------
# 12. Test Predictions on Sample Sentences
# -------------------------------
print("\n" + "="*50)
print("Extended Testing - Multiple Sample Sentences")
print("="*50 + "\n")

test_sentences = [
    "This movie is absolutely fantastic! I loved every minute of it.",
    "The worst film I have ever seen. Terrible acting and boring plot.",
    "It was okay, nothing special but not bad either.",
    "Amazing performance by the actors, highly recommended!",
    "I hated this movie. It was a complete waste of time.",
    "The plot was interesting but the ending was disappointing.",
    "Brilliant cinematography and excellent storytelling!",
    "Boring and predictable. I fell asleep halfway through.",
    "One of the best movies I've watched this year!",
    "Poor direction and weak script. Very disappointing."
]

for i, sentence in enumerate(test_sentences, 1):
    sentiment, confidence, score = predict_sentiment(sentence, model, word_index, vocab_size, max_length)
    print(f"Test {i}:")
    print(f"  Text: {sentence}")
    print(f"  Prediction: {sentiment} (Confidence: {confidence:.2%}, Score: {score:.4f})")
    print()

print("="*50)
