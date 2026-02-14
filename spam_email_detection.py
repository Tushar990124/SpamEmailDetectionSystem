# --------------------------------------------
# AI-Based Spam Email Detection System
# --------------------------------------------

# Step 1: Import Libraries
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Step 2: Create Dataset
emails = [
    "Win a free lottery now",
    "Hello how are you",
    "Claim your free prize",
    "Let's meet tomorrow",
    "Congratulations you won money",
    "Project meeting at 10am",
    "Free gift waiting for you",
    "Call me later"
]

labels = [1, 0, 1, 0, 1, 0, 1, 0]  
# 1 = Spam, 0 = Not Spam

# Step 3: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    emails, labels, test_size=0.25, random_state=42
)

# Step 4: Convert Text into Numbers (TF-IDF)
vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Step 5: Train Model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Step 6: Evaluate Model
predictions = model.predict(X_test_vec)

print("\nModel Accuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:\n")
print(classification_report(y_test, predictions))

# Step 7: Predict New Email
print("\nEnter a new email message:")
new_email = input("You: ")

new_vec = vectorizer.transform([new_email])
result = model.predict(new_vec)

if result[0] == 1:
    print("Result: Spam Email")
else:
    print("Result: Not Spam Email")
