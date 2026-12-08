
import requests
import tiktoken

# ==========================================
# TASK 3: TOKENS, COST, TEMPERATURE AND
# HALLUCINATION
# ==========================================

# ==========================================
# PART 1: TOKEN COUNTING
# ==========================================

texts = [
    "Python is a programming language.",
    "Machine learning helps computers learn from data.",
    "Artificial intelligence is used in customer support systems.",
    "Production support engineers monitor applications and resolve incidents."
]

encoding = tiktoken.get_encoding("cl100k_base")

print("\n========== TOKEN COUNT REPORT ==========")
print("TEXT | WORDS | TOKENS | WORDS PER TOKEN")

for i, text in enumerate(texts, start=1):
    word_count = len(text.split())
    token_count = len(encoding.encode(text))
    ratio = word_count / token_count if token_count else 0

    print(
        f"Text {i} | {word_count} | "
        f"{token_count} | {ratio:.2f}"
    )

print("\nToken counting completed successfully!")


# ==========================================
# PART 2: MONTHLY COST ESTIMATION
# ==========================================

daily_chats = 300
input_tokens_per_chat = 1200
output_tokens_per_chat = 300
days_per_month = 30

monthly_input_tokens = (
    daily_chats * input_tokens_per_chat * days_per_month
)

monthly_output_tokens = (
    daily_chats * output_tokens_per_chat * days_per_month
)

total_monthly_tokens = (
    monthly_input_tokens + monthly_output_tokens
)

print("\n========== MONTHLY USAGE REPORT ==========")
print("Daily Chats:", daily_chats)
print("Monthly Input Tokens:", monthly_input_tokens)
print("Monthly Output Tokens:", monthly_output_tokens)
print("Total Monthly Tokens:", total_monthly_tokens)
print("Monthly API Cost: Not calculated - trainer pricing not provided.")


# ==========================================
# PART 3: OLLAMA TEMPERATURE EXPERIMENT
# ==========================================

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "llama3.2:1b"

prompt = (
    "Write a short, friendly tagline "
    "for a payroll software product."
)


def run_experiment(temperature):

    print(f"\n========== TEMPERATURE {temperature} ==========")

    for i in range(5):

        try:
            response = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    "options": {
                        "temperature": temperature
                    },
                    "stream": False
                },
                timeout=180
            )

            response.raise_for_status()

            result = response.json()

            answer = result["message"]["content"]

            print(f"\nRun {i + 1}: {answer}")

        except requests.exceptions.RequestException as error:
            print("\nOllama connection error:", error)
            return False

    return True


print("\nStarting Ollama temperature experiment...")

temperature_zero_success = run_experiment(0)

temperature_one_success = False

if temperature_zero_success:
    temperature_one_success = run_experiment(1.0)

if temperature_zero_success and temperature_one_success:
    print("\nTemperature experiment completed successfully!")


# ==========================================
# PART 4: HALLUCINATION COMPARISON
# ==========================================

def hallucination_test(question, title):

    print(f"\n========== {title} ==========")

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": question
                    }
                ],
                "options": {
                    "temperature": 0
                },
                "stream": False
            },
            timeout=180
        )

        response.raise_for_status()

        result = response.json()

        answer = result["message"]["content"]

        print("Question:", question)
        print("Model Response:", answer)

        return answer

    except requests.exceptions.RequestException as error:
        print("Ollama connection error:", error)
        return None


fictional_question = (
    "What year did the fictional Zorvian Employee Portal Act "
    "of 1893 establish the first lunar payroll office?"
)

answer_without_instruction = hallucination_test(
    fictional_question,
    "WITHOUT UNCERTAINTY INSTRUCTION"
)

answer_with_instruction = hallucination_test(
    fictional_question + " Say I don't know if unsure.",
    "WITH UNCERTAINTY INSTRUCTION"
)


# ==========================================
# FINAL STATUS
# ==========================================

print("\n========== TASK 3 EXECUTION SUMMARY ==========")
print("Token Counting: Completed")
print("Monthly Usage Calculation: Completed")
print("Temperature Experiment:",
      "Completed" if temperature_zero_success and temperature_one_success
      else "Not completed")
print("Hallucination Test:",
      "Completed" if answer_without_instruction is not None
      and answer_with_instruction is not None
      else "Not completed")

print("\n========== TASK 3 PROGRAM FINISHED ==========")
