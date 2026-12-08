
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# 12 FAQs covering HR, IT and Payroll
faqs = [
    {
        "question": "How do I reset my employee portal password?",
        "answer": "Use Forgot Password on the sign-in page and follow the email instructions.",
        "area": "HR"
    },
    {
        "question": "Where can I update my home address?",
        "answer": "Open My Profile, choose Personal Details and update your address.",
        "area": "HR"
    },
    {
        "question": "How can I apply for annual leave?",
        "answer": "Open the Leave section, select Apply, enter dates and submit for approval.",
        "area": "HR"
    },
    {
        "question": "What are the work from home rules?",
        "answer": "Follow the company remote-work policy and obtain manager approval where required.",
        "area": "HR"
    },
    {
        "question": "How do I request a new laptop?",
        "answer": "Create an IT service request and select Hardware Request.",
        "area": "IT"
    },
    {
        "question": "I cannot connect to the office VPN. What should I do?",
        "answer": "Check your internet connection and contact IT support if VPN access still fails.",
        "area": "IT"
    },
    {
        "question": "How can I report a software problem?",
        "answer": "Raise an IT ticket with the error message and steps to reproduce it.",
        "area": "IT"
    },
    {
        "question": "Where can I find the approved software list?",
        "answer": "Check the IT knowledge base or contact the service desk.",
        "area": "IT"
    },
    {
        "question": "When is salary credited each month?",
        "answer": "Salary is normally credited on the payroll date published by the payroll team.",
        "area": "Payroll"
    },
    {
        "question": "Where can I download my payslip?",
        "answer": "Sign in to the employee portal and open Payroll or Payslips.",
        "area": "Payroll"
    },
    {
        "question": "How do I correct a mistake in my payslip?",
        "answer": "Contact payroll with the pay period and details of the suspected error.",
        "area": "Payroll"
    },
    {
        "question": "How can I update my bank account for salary?",
        "answer": "Submit updated bank details through the approved payroll process.",
        "area": "Payroll"
    }
]

# Load embedding model
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

questions = [item["question"] for item in faqs]
embeddings = model.encode(questions, convert_to_numpy=True)


# Implement cosine similarity using NumPy
def cosine_similarity(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


# Semantic search
def semantic_search(query, top_k=3):
    query_vector = model.encode([query], convert_to_numpy=True)[0]

    scores = [
        cosine_similarity(query_vector, vector)
        for vector in embeddings
    ]

    order = np.argsort(scores)[::-1][:top_k]

    return [
        {
            "question": faqs[i]["question"],
            "answer": faqs[i]["answer"],
            "area": faqs[i]["area"],
            "score": round(scores[i], 4)
        }
        for i in order
    ]


# Keyword search
def keyword_search(query):
    terms = [word.lower() for word in query.split() if len(word) > 2]
    scored = []

    for item in faqs:
        text = (item["question"] + " " + item["answer"]).lower()
        score = sum(term in text for term in terms)

        if score > 0:
            scored.append((score, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)

    return [
        {
            "question": item["question"],
            "answer": item["answer"],
            "area": item["area"],
            "keyword_score": score
        }
        for score, item in scored[:3]
    ]


# Required test queries
test_queries = [
    "I cannot log in",
    "when is salary credited",
    "work from home rules",
    "My computer cannot join the corporate network",
    "When do employees get paid?"
    "I need to access my employee account but my sign-in details are not accepted"
]
comparison_rows = []

for query in test_queries:
    keyword = keyword_search(query)
    semantic = semantic_search(query, top_k=3)

    comparison_rows.append({
        "Query": query,
        "Keyword result": " | ".join(
            x["question"] for x in keyword
        ) or "No match",
        "Semantic result": " | ".join(
            x["question"] for x in semantic
        )
    })

    print("\nQUERY:", query)
    print("\nKEYWORD SEARCH:")
    print(keyword)

    print("\nSEMANTIC SEARCH:")
    print(semantic)

# Save comparison table
comparison = pd.DataFrame(comparison_rows)
comparison.to_csv("task2_comparison.csv", index=False)

print("\nCOMPARISON TABLE")
print(comparison.to_string(index=False))

print("\nSaved task2_comparison.csv successfully!")
