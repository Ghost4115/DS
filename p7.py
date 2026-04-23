import nltk
from nltk.tokenize import word_tokenize
from nltk.tag import pos_tag
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd

# Download required resources (fixed for latest NLTK)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)
nltk.download('averaged_perceptron_tagger_eng', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# Document
document = """
Machine learning is a subset of artificial intelligence.
It enables computers to learn from data and improve performance.
Deep learning uses neural networks for complex tasks like image recognition.
"""

print("=== Original Document ===")
print(document)

# 1. Tokenization
tokens = word_tokenize(document.lower())
print("\n=== Tokens ===")
print(tokens[:20])

# 2. POS Tagging
pos_tags = pos_tag(tokens)
print("\n=== POS Tags (first 10) ===")
print(pos_tags[:10])

# 3. Stop Words Removal
stop_words = set(stopwords.words('english'))
filtered = [w for w in tokens if w.isalpha() and w not in stop_words]
print("\n=== After Stop Word Removal ===")
print(filtered)

# 4. Stemming
stemmer = PorterStemmer()
stemmed = [stemmer.stem(w) for w in filtered]
print("\n=== After Stemming ===")
print(stemmed)

# 5. Lemmatization (with POS)
lemmatizer = WordNetLemmatizer()

def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return 'a'
    elif tag.startswith('V'):
        return 'v'
    elif tag.startswith('N'):
        return 'n'
    elif tag.startswith('R'):
        return 'r'
    else:
        return 'n'

lemmatized = [
    lemmatizer.lemmatize(word, get_wordnet_pos(tag))
    for word, tag in pos_tag(filtered)
]

print("\n=== After Lemmatization ===")
print(lemmatized)

# 6. TF-IDF
corpus = [
    "Machine learning is a subset of artificial intelligence.",
    "Deep learning uses neural networks for image recognition.",
    "Data science uses machine learning and statistics."
]

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(corpus)

df_tfidf = pd.DataFrame(
    tfidf_matrix.toarray(),
    columns=vectorizer.get_feature_names_out()
).round(2)

print("\n=== TF-IDF Matrix ===")
print(df_tfidf.to_string(index=False))