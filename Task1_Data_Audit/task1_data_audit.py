import pandas as pd

# Create support ticket data
tickets = [
    ("Invoice amount is incorrect", "Billing"),
    ("I was charged twice", "Billing"),
    ("Payment failed but money was deducted", "Billing"),
    ("Need a copy of my invoice", "Billing"),
    ("Refund is not received", "Billing"),
    ("Subscription renewal amount is wrong", "Billing"),
    ("Please update my billing address", "Billing"),
    ("Payment method is not working", "Billing"),
    ("Extra charges on my invoice", "Billing"),
    ("I need outstanding balance details", "Billing"),
    ("Invoice total does not match", "Billing"),
    ("Payment confirmation is missing", "Billing"),
    ("Application is showing a blank screen", "Technical"),
    ("Website is loading very slowly", "Technical"),
    ("Error while uploading documents", "Technical"),
    ("Mobile application crashes", "Technical"),
    ("Search feature is not working", "Technical"),
    ("Dashboard is not loading", "Technical"),
    ("Server connection error appears", "Technical"),
    ("Password reset page is not opening", "Technical"),
    ("Report download is not working", "Technical"),
    ("Unable to connect to VPN", "Technical"),
    ("Page freezes after submission", "Technical"),
    ("Email notification is not received", "Technical"),
    ("I cannot log in to my account", "Account"),
    ("Please unlock my account", "Account"),
    ("I want to update my profile", "Account"),
    ("My account has been disabled", "Account"),
    ("Change my registered phone number", "Account"),
    ("I forgot my username", "Account"),
    ("Please activate my account", "Account"),
    ("Change my registered email", "Account"),
    ("Profile details are not saving", "Account"),
    ("I cannot access account settings", "Account"),
    ("Deactivate my old account", "Account"),
    ("I need to change my password", "Account"),
    ("Account verification link expired", "Account"),
    ("My user role is missing", "Account")
]

df = pd.DataFrame(tickets, columns=["text", "category"])

# Add missing values
df.loc[2, "text"] = None
df.loc[7, "text"] = None
df.loc[12, "text"] = None
df.loc[20, "category"] = None
df.loc[30, "category"] = None

# Add inconsistent casing
df.loc[0, "category"] = "billing"
df.loc[13, "category"] = "TECHNICAL"
df.loc[25, "category"] = "account"

# Add 8 duplicate rows
df = pd.concat([df, df.iloc[:8]], ignore_index=True)

# Save raw dataset
df.to_csv("tickets_raw.csv", index=False)

print("Raw dataset created successfully!")
print("Total rows:", len(df))
print(df.head())

# DATA QUALITY AUDIT

print("\n========== DATA QUALITY AUDIT ==========")

# Read raw CSV file
df = pd.read_csv("tickets_raw.csv")

# 1. Total number of records
print("\nTotal Records:")
print(len(df))

# 2. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Calculate missing percentage
print("\nMissing Percentage:")
print((df.isnull().mean() * 100).round(2))

# 3. Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 4. Check category balance
print("\nCategory Balance:")
print(df["category"].value_counts(dropna=False))

print("\n========== AUDIT COMPLETED ==========")

# DATA CLEANING

print("\n========== DATA CLEANING ==========")

# Read raw dataset
df = pd.read_csv("tickets_raw.csv")

# Before cleaning
before_rows = len(df)
before_duplicates = df.duplicated().sum()

print("Rows before cleaning:", before_rows)
print("Duplicates before cleaning:", before_duplicates)

# Standardize category names
df["category"] = df["category"].str.strip().str.title()

# Replace missing ticket descriptions
df.loc[df["text"].isna(), "text"] = [
    f"Ticket description not provided {i+1}"
    for i in range(df["text"].isna().sum())
]
# Replace missing categories with the most common category
df["category"] = df["category"].fillna(
    df["category"].mode()[0]
)

# Remove duplicate records
df = df.drop_duplicates().reset_index(drop=True)

# After cleaning
after_rows = len(df)

print("\nRows after cleaning:", after_rows)
print("Duplicates after cleaning:", df.duplicated().sum())
print("Missing values after cleaning:")
print(df.isnull().sum())

# Save cleaned dataset
df.to_csv("tickets_clean.csv", index=False)

# Before and after summary
print("\n========== BEFORE AND AFTER SUMMARY ==========")
print("Before cleaning:", before_rows)
print("After cleaning:", after_rows)
print("Records removed:", before_rows - after_rows)

print("\nCleaned dataset saved successfully!")

# MACHINE LEARNING MODEL EVALUATION

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# Load cleaned dataset
df = pd.read_csv("tickets_clean.csv")

X = df["text"]
y = df["category"]

# Split data into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# BASELINE MODEL
majority_category = y_train.mode()[0]

baseline_predictions = [majority_category] * len(y_test)

# TF-IDF VECTORIZATION
vectorizer = TfidfVectorizer(
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# LOGISTIC REGRESSION MODEL
model = LogisticRegression(max_iter=1000)

model.fit(X_train_tfidf, y_train)

predictions = model.predict(X_test_tfidf)

# EVALUATION FUNCTION
def evaluate_model(name, actual, predicted):

    print("\n==========", name, "==========")

    accuracy = accuracy_score(actual, predicted)

    f1 = f1_score(
        actual,
        predicted,
        average="macro",
        zero_division=0
    )

    print("Accuracy:", round(accuracy, 2))
    print("Macro F1 Score:", round(f1, 2))

    print("Confusion Matrix:")

    print(confusion_matrix(
        actual,
        predicted,
        labels=["Account", "Billing", "Technical"]
    ))

# Evaluate baseline
evaluate_model(
    "BASELINE MODEL",
    y_test,
    baseline_predictions
)

# Evaluate Logistic Regression
evaluate_model(
    "TF-IDF + LOGISTIC REGRESSION",
    y_test,
    predictions
)

# MISCLASSIFIED TICKETS

print("\n========== MISCLASSIFIED TICKETS ==========")

results = pd.DataFrame({
    "Ticket": X_test.values,
    "Actual Category": y_test.values,
    "Predicted Category": predictions
})

# Filter incorrect predictions
misclassified = results[
    results["Actual Category"] != results["Predicted Category"]
]

print("\nTotal Misclassified Tickets:", len(misclassified))

print("\nFirst 3 Misclassified Tickets:")

if len(misclassified) == 0:
    print("No misclassified tickets found in this test run.")
else:
    print(misclassified.head(3).to_string(index=False))