# 🧠 AI Tools Assignment 

### 💻 Course: PLP AI Tools   
### 📅 Date: October 2025  

---

## 🧩 Overview

This project demonstrates practical use of **AI tools and frameworks** through three key tasks:  
- Classical Machine Learning using **Scikit-learn**  
- Deep Learning using **TensorFlow/Keras**  
- Natural Language Processing using **spaCy**

The goal is to explore how these tools can be applied to solve real-world problems while gaining hands-on experience in model building, evaluation, and ethical AI usage.

---

## 🌱 Part 1 – Classical ML with Scikit-learn

### 📋 Objective  
Use the **Iris Species Dataset** to train a Decision Tree Classifier that predicts the type of iris flower based on petal and sepal features.

### ⚙️ Tools Used  
- `Scikit-learn`
- `Pandas`
- `Matplotlib`

### 💬 Description  
The script (`task1_iris.py`) performs:
1. Data loading and preprocessing  
2. Splitting data into training and test sets  
3. Training a Decision Tree Classifier  
4. Evaluating accuracy, precision, and recall  

### 🔍 Sample Output
Model Accuracy: 0.97
Precision: 0.96
Recall: 0.95

---

## 🧠 Part 2 – Deep Learning with TensorFlow/Keras

### 📋 Objective  
Train a **Convolutional Neural Network (CNN)** to classify handwritten digits using the **MNIST dataset**.

### ⚙️ Tools Used  
- `TensorFlow`
- `Keras`
- `Matplotlib`
- `NumPy`

### 💬 Description  
The script (`task2_mnist_cnn.py`) performs:
1. Loading and normalizing the MNIST dataset  
2. Defining a CNN architecture with convolutional, pooling, and dense layers  
3. Training the model to achieve over 95% accuracy  
4. Displaying predictions on sample images  

### 🔍 Sample Output
Test Accuracy: 0.98
Predicted: 7 | Actual: 7
Predicted: 2 | Actual: 2

---

## 🗣️ Part 3 – NLP with spaCy

### 📋 Objective  
Perform **Named Entity Recognition (NER)** and **Sentiment Analysis** on Amazon Product Reviews.

### ⚙️ Tools Used  
- `spaCy`  
- Pre-trained model: `en_core_web_sm`

### 💬 Description  
The script (`task3_spacy_nlp.py`) identifies named entities (like brands and products) and performs simple sentiment analysis using rule-based logic.

### 🔍 Sample Output
Review: I love my new Samsung phone! The camera is amazing.
Entities: ['Samsung']
Sentiment: Positive 😊

---

## ⚖️ Ethical Considerations

### 🔒 Data Privacy  
All datasets used are publicly available and anonymized. However, in real-world scenarios, sensitive data should always be handled ethically.

### ⚖️ Fairness & Bias  
Models can inherit bias from datasets. Using techniques such as **TensorFlow Fairness Indicators** and **data balancing** can help improve fairness and reduce bias.

---

## 🚀 How to Run the Project

### 🧰 Step 1: Install Dependencies
```bash
pip install scikit-learn tensorflow spacy matplotlib pandas numpy
python -m spacy download en_core_web_sm
```
### 🧠 Step 2: Run Each Task
```bash
python task1_iris.py
python task2_mnist_cnn.py
python task3_spacy_nlp.py
```

---

## SDG Impact

This project aligns with UN SDG 9 (Industry, Innovation, and Infrastructure) and SDG 3 (Good Health and Well-being) by demonstrating how AI technologies can power intelligent solutions in areas like healthcare, automation, and data-driven innovation.

---

## ✨ Final Thoughts

Through this assignment, I learned how AI tools like Scikit-learn, TensorFlow, and spaCy work together to power different aspects of Artificial Intelligence — from machine learning and computer vision to natural language processing.

It was an exciting hands-on experience that deepened my understanding of how these frameworks form the backbone of intelligent systems in today’s world.


