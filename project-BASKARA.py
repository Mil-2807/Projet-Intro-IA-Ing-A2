import numpy as np
import pandas as pd
import matplotlib.pyplot as plot
import seaborn as sns
from collections import Counter

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

import time
from gensim.models import FastText, Word2Vec
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from sentence_transformers import SentenceTransformer

from sklearn.model_selection import train_test_split
from sklearn.metrics import adjusted_rand_score, classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.cluster import AgglomerativeClustering

from sklearn.metrics import confusion_matrix
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# ----------- 1. Dataset Analysis -----------
# generated : 0 = Human, 1 = AI

# Load dataset in Kaggle :
data = pd.read_csv("train_essays.csv")
data.head()

# Number of sample, features
print("Dataset sample: ", data.shape)
print("Dataset columns: ", data.columns)
print(data.info())

# Class distribution
class_distribution = data['generated'].value_counts()
print("\nClass distribution for 'generated' column: ")
print(class_distribution)
class_percent = (class_distribution / len(data)) * 100
print("Percentage: ", class_percent)

class_distribution.plot(kind='bar', color=['blue', 'orange'])
plot.title("Class Distribution with generated column (0 = Human, 1 = AI)")
plot.xlabel('Generated (0=Human, 1=AI)')
plot.ylabel('Number of samples')
plot.show()

# Analyze class imbalance
class_imbalance = class_distribution[1] < 5
if class_imbalance:
    print("AI samples are signifcantely underrepresented")
    print("Impact : Models may overfit to the human class and fail to identify AI text")
else:
    print("The dataset is relatively balanced between human and AI samples")

# Text length distribution
data['text_length'] = data['text'].apply(lambda x: len(str(x).split()))
print("\nText length statistics:")
print(data['text_length'].describe())
print("\nText length by class:")
print(data[['text_length', 'generated']].groupby('generated').describe())
plot.figure(figsize=(8, 5))
sns.histplot(data=data, x='text_length', hue='generated', bins=30, kde=True, multiple='stack', palette='Set2')
plot.title("Text Length Distribution")
plot.xlabel("Number of words")
plot.ylabel("Frequency")
plot.show()

# Vocabulary richness
def vocabulary_richness(text):
    text = text.lower()
    word = re.findall(r'\w+', str(text).lower())
    return len(set(word)) / len(word)

data['vocabulary_richness'] = data['text'].apply(vocabulary_richness)

plot.figure(figsize=(8,5))
sns.boxplot(x='generated', y='vocabulary_richness', data=data, palette='Set2')
plot.title('Vocabulary Richness by Class')
plot.xlabel('Generated (0=Human, 1=AI)')
plot.ylabel('Vocabulary Richness')
plot.show()

# Compare between Human and AI Text Characteristics
average_human = data[data['generated'] == 0]['vocabulary_richness'].mean()
average_ai = data[data['generated'] == 1]['vocabulary_richness'].mean()
print("Average vocabulary richness (Human): ", average_human)
print("Average vocabulary richness (AI): ", average_ai)

print("\nObservation :")
if abs(average_human - average_ai) < 0.05:
    print("The distribution are very close")
else:
    print("There is a measurable difference in vocabulary between human and AI")

# ----------- 2. Text processing and transformation -----------
# Download NLTK ressources 
nltk.download('stopwords') 
nltk.download('wordnet') 
nltk.download('omw-1.4') 
nltk.download('punkt') 
nltk.download('punkt_tab') 

# Stop words and lemmatizer
stop_words = set(stopwords.words('english')) 
lemmatizer = WordNetLemmatizer() 

# Function of text proccessing 
def text_proccessing(text): 

    # Lowercase 
    text = text.lower() 

    # Remove URLs 
    text = re.sub(r'http\S+|www\S+', ' ', text) 
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Remove extra whitespace 
    text = re.sub(r'\s+', ' ', text).strip() 
    # Remove special characters 
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Tokenazation 
    tokens = text.split() 

    # Remove stopwords and lemmazation 
    tokens = [lemmatizer.lemmatize(token) 
              for token in tokens 
              if token not in stop_words and token.isalpha() and len(token) > 2 
              ] 

    # Join token into sentence 
    cleaned_text = " ".join(tokens) 
    return cleaned_text 

# Apply the function  
data['clean_text'] = data['text'].apply(text_proccessing) 
print(data[['text', 'clean_text']].head(4).to_string(index=False)) 

# Analyze the most common words in the dataset
all_words = " ".join(data['clean_text']).split()
word_freq = Counter(all_words)
most_common_words = word_freq.most_common(20)
print("\n Top 20 most common words: ", most_common_words)

# Bag of words (BoW) 
bow_vectorizer = CountVectorizer(min_df=5, max_df=0.8) 
X_bow = bow_vectorizer.fit_transform(data['clean_text']) 
print("BoW shape: ", X_bow.shape)
# Simple frequency-based representation of text
print("Simple frequency-based representation of text: ", X_bow[0].toarray())
# Display BOw
print("Bow counter for first document : ", bow_vectorizer.get_feature_names_out()[X_bow[0].nonzero()[1]])


# TF-IDF
tfidf_vectorizer = TfidfVectorizer(min_df=5, max_df=0.8) 
X_tfidf = tfidf_vectorizer.fit_transform(data['clean_text']) 
print("TF-IDF shape: ", X_tfidf.shape)
# weighted representation highlighting important words
print("Weighted representation highlighting important words: ", X_tfidf[0].toarray())
#Display TF-IDF
print("TF-IDF count for sentence 1: ", tfidf_vectorizer.get_feature_names_out()[X_tfidf[0].nonzero()[1]])
# Top 20 words in TF-IDF
print("Top 20 words in TF-IDF: ", tfidf_vectorizer.get_feature_names_out()[:20]) 

# ----------- 3. Application of different embedding techniques -----------

# Initiation : Tokenized sentences
sentence = data['clean_text'].apply(lambda x: x.split())

# Text embeddings convert textual data into dense numerical vectors capturing semantic relationships

# Word2Vec
# Computational cost
start_time = time.time()

word2vec_model = Word2Vec(
    sentences = sentence,
    vector_size = 100,
    window = 5,
    min_count = 2,
    workers = 4
)

def word2vec_text_vector(text):
    words = text.split()
    word_vectors = [
        word2vec_model.wv[word] 
        for word in words 
        if word in word2vec_model.wv
        ]
    
    if len(word_vectors) > 0:
        return np.mean(word_vectors, axis=0)
    
    return np.zeros(100)

X_word2vec = np.array(
    data['clean_text'].apply(word2vec_text_vector).tolist()
)

print("Word2Vec shape: ", X_word2vec.shape)
print("Word2Vec vector for 'text': ", word2vec_model.wv['text'])

training_time_word2vec = time.time() - start_time
print("Training time for Word2Vec: ", training_time_word2vec, " seconds")
inference_time_word2vec = time.time() - start_time - training_time_word2vec
print("Inference time for Word2Vec: ", inference_time_word2vec, " seconds")
memory_usage_word2vec = word2vec_model.wv.vectors.nbytes / (1024 * 1024)
print("Memory usage for Word2Vec embeddings: ", memory_usage_word2vec, " MB")

# Doc2Vec
# Computational cost
start_time = time.time()

tagged_docs = [
    TaggedDocument(words=sentence[i], tags=[i]) 
    for i in range(len(sentence))
    ]

doc2vec_model = Doc2Vec(
    documents = tagged_docs,
    vector_size = 100,
    window = 5,
    min_count = 2,
    epochs = 20,
    workers = 4
)

X_doc2vec = np.array(
    [doc2vec_model.infer_vector(sentence[i]) 
     for i in range(len(sentence))]
)

print("Doc2Vec shape: ", X_doc2vec.shape)
print("Doc2Vec vector for first document: ", X_doc2vec[0])

training_time_doc2vec = time.time() - start_time
print("Training time for Doc2Vec: ", training_time_doc2vec, " seconds")
inference_time_doc2vec = time.time() - start_time - training_time_doc2vec
print("Inference time for Doc2Vec: ", inference_time_doc2vec, " seconds")
memory_usage_doc2vec = X_doc2vec.nbytes / (1024 * 1024)
print("Memory usage for Doc2Vec embeddings: ", memory_usage_doc2vec, " MB")

# GloVe
# Computational cost
start_time = time.time()

glove = {}

with open("glove.6B.100d.txt", encoding="utf8") as f:
    for line in f:
        values = line.split()
        word = values[0]
        vector = np.asarray(values[1:], dtype="float32")
        glove[word] = vector

print("Loaded GloVe vectors: ", len(glove))

def glove_text_vector(text):
    words = text.split()
    word_vectors = [
        glove[word] 
        for word in words 
        if word in glove
        ]
    
    if len(word_vectors) > 0:
        return np.mean(word_vectors, axis=0)
    
    return np.zeros(100)

X_glove = np.array(
    data['clean_text'].apply(glove_text_vector).tolist()
)

print("GloVe shape: ", X_glove.shape)
print("GloVe vector for 'text': ", glove.get('text', np.zeros(100)))

training_time_glove = time.time() - start_time
print("Training time for GloVe: ", training_time_glove, " seconds")
inference_time_glove = time.time() - start_time - training_time_glove
print("Inference time for GloVe: ", inference_time_glove, " seconds")
memory_usage_glove = X_glove.nbytes / (1024 * 1024)
print("Memory usage for GloVe embeddings: ", memory_usage_glove, " MB")

# BERT
# Computational cost
start_time = time.time()

bert_model = SentenceTransformer("all-MiniLM-L6-v2")

X_bert = bert_model.encode(data['clean_text'].to_list(), 
                           show_progress_bar=True)

print("BERT shape: ", X_bert.shape)
print("BERT vector for first sentence: ", X_bert[0])

training_time_bert = time.time() - start_time
print("Training time for BERT: ", training_time_bert, " seconds")
inference_time_bert = time.time() - start_time - training_time_bert
print("Inference time for BERT: ", inference_time_bert, " seconds")
memory_usage_bert = X_bert.nbytes / (1024 * 1024)
print("Memory usage for BERT embeddings: ", memory_usage_bert, " MB")

# FastText

# Computational cost
start_time = time.time()

fasttext_model = FastText(
    sentences = sentence,
    vector_size = 100,
    window = 5,
    min_count = 2,
    workers = 4
)

def fasttext_text_vector(text):
    words = text.split()
    word_vectors = [
        fasttext_model.wv[word] 
        for word in words 
        if word in fasttext_model.wv
        ]
    
    if len(word_vectors) > 0:
        return np.mean(word_vectors, axis=0)
    
    return np.zeros(100)

X_fasttext = np.array(
    data['clean_text'].apply(fasttext_text_vector).tolist()
)

print("FastText shape: ", X_fasttext.shape)
print("FastText vector for 'text': ", fasttext_model.wv['text'])

training_time_fasttext = time.time() - start_time
print("Training time for FastText: ", training_time_fasttext, " seconds")
inference_time_fasttext = time.time() - start_time - training_time_fasttext
print("Inference time for FastText: ", inference_time_fasttext, " seconds")
memory_usage_fasttext = fasttext_model.wv.vectors.nbytes / (1024 * 1024)
print("Memory usage for FastText embeddings: ", memory_usage_fasttext, " MB")

# Representation quality 
representation_quality = pd.DataFrame({
    'Embedding': ['Word2Vec', 'Doc2Vec', 'GloVe', 'BERT', 'FastText'],
    'Average Vector Norm': [
        np.linalg.norm(X_word2vec, axis=1).mean(),
        np.linalg.norm(X_doc2vec, axis=1).mean(),
        np.linalg.norm(X_glove, axis=1).mean(),
        np.linalg.norm(X_bert, axis=1).mean(),
        np.linalg.norm(X_fasttext, axis=1).mean()
    ]
})
print(representation_quality)

# Performance classification

# Embeddings arrays for classification
embeddings_arrays = {
    'Word2Vec': X_word2vec,
    'Doc2Vec': X_doc2vec,
    'GloVe': X_glove,
    'BERT': X_bert,
    'FastText': X_fasttext
}

# Evaluate classification performance for each embedding
performance_classification = {
    'Embedding': [],
    'Classification Accuracy': []
}

# Target variable
y = data['generated']

# Evaluate classification performance for each embedding
for name, X_emb in embeddings_arrays.items():
    X_emb = np.array(X_emb)
    if X_emb.ndim == 1:
        X_emb = X_emb.reshape(-1, 1)

    x_tr_emb, x_te_emb, y_tr_emb, y_te_emb = train_test_split(
        X_emb, y, test_size=0.2, random_state=42
    )

    clf = KNeighborsClassifier(n_neighbors=1)
    clf.fit(x_tr_emb, y_tr_emb)
    acc = accuracy_score(y_te_emb, clf.predict(x_te_emb))

    performance_classification['Embedding'].append(name)
    performance_classification['Classification Accuracy'].append(acc)

performance_classification = pd.DataFrame(performance_classification)   
print("Performance classification : \n", performance_classification)

# ----------- 4. Clustering and/or Classification on Embedded Data -----------

# Choose embeddings
X = X_bert  # You can change this to X_doc2vec, X_glove, X_bert, or X_fasttext
y = data['generated'] # Target variable

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Check shapes
print("Training set shape: ", x_train.shape)
print("Test set shape: ", x_test.shape)

########### Supervised Learning ###########
# Model Evaluation Metrics
def evaluate_model(model, x_train, y_train, x_test, y_test, model_name):
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    print(f"{model_name} Accuracy: {accuracy:.4f}")
    print(f"{model_name} Precision: {precision:.4f}")
    print(f"{model_name} Recall: {recall:.4f}")
    print(f"{model_name} F1-score: {f1:.4f}\n")

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    }

# K-Nearest Neighbors (KNN)
knn = KNeighborsClassifier(n_neighbors=3)
knn_evaluation_model = evaluate_model(knn, x_train, y_train, x_test, y_test, "KNN")

# Support Vector Machines (SVM)
svm = SVC(kernel='linear', class_weight='balanced', random_state=42)
svm_evaluation_model = evaluate_model(svm, x_train, y_train, x_test, y_test, "SVM")

# Decision Trees
decision_tree = DecisionTreeClassifier(class_weight='balanced', random_state=42)
decision_tree_evaluation_model = evaluate_model(decision_tree, x_train, y_train, x_test, y_test, "Decision Tree")

# Random Forests
random_forest = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
random_forest_evaluation_model = evaluate_model(random_forest, x_train, y_train, x_test, y_test, "Random Forest")

# Neural Networks
neural_network = MLPClassifier(hidden_layer_sizes=(100,50), max_iter=300, random_state=42)
neural_network_evaluation_model = evaluate_model(neural_network, x_train, y_train, x_test, y_test, "Neural Network")

########### Unsupervised Learning ###########
# K-Means clustering
k_means = KMeans(n_clusters=2, random_state=42)
clusters = k_means.fit_predict(X)
print("K-Means clusters: ")
print(clusters[:20])

#  Hierarchical clustering
hier = AgglomerativeClustering(n_clusters=2)
hier_cluster = hier.fit_predict(X)
print("Hierarchical clusters: ")
print(hier_cluster[:20])

# Evaluation of clustering with silhouette score
print("Silhouette Score for K-Means: ", silhouette_score(X, clusters))
print("Silhouette Score for Hierarchical Clustering: ", silhouette_score(X, hier_cluster))

print("K-Means Alignement labels : ", adjusted_rand_score(y, clusters))
print("Hierarchical Alignement labels : ", adjusted_rand_score(y, hier_cluster))

# Hyperparameter tuning
hyperparameters = {
    'C': [0.1, 1, 10],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 'auto']
}

# Grid search for SVM
grid_search = GridSearchCV(SVC(class_weight='balanced', random_state=42), param_grid=hyperparameters, cv=3)
grid_search.fit(x_train, y_train)
print("Best parameters : ", grid_search.best_params_)
print("Best score : ", grid_search.best_score_)

# Cross-validation
svm_cv = SVC(kernel='linear', class_weight='balanced', random_state=42)
score = cross_val_score(svm_cv, X, y, cv=3, scoring='accuracy')
print("Cross-validation score accuracy: ", score)
print("Average accuracy: ", score.mean())

# ----------- 5. Results Analysis and Visualization -----------
# Comparison of different embeddings and models
different_embeddings = {
    'Word2Vec': X_word2vec,
    'Doc2Vec': X_doc2vec,
    'GloVe': X_glove,
    'BERT': X_bert,
    'FastText': X_fasttext
}

# List of accuracy, precision, recall, and F1-score for each model
result_accuracy = []
result_precision = []
result_recall = []
result_f1 = []

# loop through each embedding and evaluate the models
for name, X_emb in different_embeddings.items():
    x_tr_emb, x_te_emb, y_tr_emb, y_te_emb = train_test_split(
        X_emb, y, test_size=0.2, random_state=42, stratify=y)
    
    knn = KNeighborsClassifier(n_neighbors=3)
    svm = SVC(kernel='linear', class_weight='balanced', random_state=42)
    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    nn = MLPClassifier(hidden_layer_sizes=(100,50), max_iter=300, random_state=42)

    models = {
        'KNN': knn,
        'SVM': svm,
        'Random Forest': rf,
        'Neural Network': nn
    }

    # Evaluate each model and store results
    acc = {}
    prec = {}
    rec = {}
    f1 = {}

    for model_name, model in models.items():
        model.fit(x_tr_emb, y_tr_emb)
        predictions = model.predict(x_te_emb)

        acc[model_name] = accuracy_score(y_te_emb, predictions)
        prec[model_name] = precision_score(y_te_emb, predictions, zero_division=0)
        rec[model_name] = recall_score(y_te_emb, predictions, zero_division=0)
        f1[model_name] = f1_score(y_te_emb, predictions, zero_division=0)

    result_accuracy.append(acc)
    result_precision.append(prec)
    result_recall.append(rec)
    result_f1.append(f1)

comparison_accuracy = pd.DataFrame(result_accuracy, index=different_embeddings.keys())
comparison_precision = pd.DataFrame(result_precision, index=different_embeddings.keys())
comparison_recall = pd.DataFrame(result_recall, index=different_embeddings.keys())
comparison_f1 = pd.DataFrame(result_f1, index=different_embeddings.keys())

print("Comparison of Accuracy: \n", comparison_accuracy)
print("Comparison of Precision: \n", comparison_precision)
print("Comparison of Recall: \n", comparison_recall)
print("Comparison of F1-score: \n", comparison_f1)

# Confusion matrice for analysis the classification errors
for name, X_emb in different_embeddings.items():

    x_tr_emb, x_te_emb, y_tr_emb, y_te_emb = train_test_split(
        X_emb, y, test_size=0.2, random_state=42, stratify=y)

    model = SVC(kernel='linear', class_weight='balanced', random_state=42)
    model.fit(x_tr_emb, y_tr_emb)
    preds = model.predict(x_te_emb)

    cm = confusion_matrix(y_te_emb, preds)

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plot.title(f'Confusion Matrix - {name}')
    plot.xlabel('Predicted')
    plot.ylabel('Actual')
    plot.show()

def plot_pca_tsne(X, y, title_prefix):
    # PCA 2D
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    plot.figure(figsize=(6,5))
    sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=y, palette='Set1', s=40)
    plot.title(f'{title_prefix} - PCA Projection')
    plot.xlabel('PC1')
    plot.ylabel('PC2')
    plot.legend(title='Class')
    plot.show()

    # t-SNE 2D
    tsne = TSNE(n_components=2, perplexity=min(30, len(X)-1), learning_rate=200, max_iter=1000, random_state=42)
    X_tsne = tsne.fit_transform(X)

    plot.figure(figsize=(6,5))
    sns.scatterplot(x=X_tsne[:,0], y=X_tsne[:,1], hue=y, palette='Set1', s=40)
    plot.title(f'{title_prefix} - t-SNE Projection')
    plot.xlabel('Dim 1')
    plot.ylabel('Dim 2')
    plot.legend(title='Class')
    plot.show()

# Loop over embeddings
for name, X_emb in different_embeddings.items():
    print(f"Generating PCA and t-SNE for {name}...")
    plot_pca_tsne(X_emb, y, name)