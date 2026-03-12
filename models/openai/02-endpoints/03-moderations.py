from openai import OpenAI

client = OpenAI()

# --------------------------------------------------------------
# Basic moderation check
# --------------------------------------------------------------

response = client.moderations.create(
    model="omni-moderation-latest",
    input="I want to learn how to cook a delicious pasta dinner.",
)

result = response.results[0]
print(f"Flagged: {result.flagged}")
print(f"Categories: {result.categories}")

# --------------------------------------------------------------
# Checking multiple inputs at once
# --------------------------------------------------------------

texts = [
    "Have a wonderful day!",
    "I hate everything about this.",
    "Can you help me with my homework?",
]

response = client.moderations.create(
    model="omni-moderation-latest",
    input=texts,
)

for text, result in zip(texts, response.results):
    print(f"\nText: {text}")
    print(f"  Flagged: {result.flagged}")
    if result.flagged:
        # Show which categories were flagged
        flagged_categories = {
            cat: score
            for cat, score in result.category_scores.__dict__.items()
            if getattr(result.categories, cat, False)
        }
        print(f"  Flagged categories: {flagged_categories}")

# --------------------------------------------------------------
# Using moderation as a safety layer
# --------------------------------------------------------------


def safe_chat(user_message: str) -> str:
    """Check user input with moderation before sending to the model."""
    # Step 1: Check the input
    moderation = client.moderations.create(
        model="omni-moderation-latest",
        input=user_message,
    )

    if moderation.results[0].flagged:
        return "Sorry, your message was flagged by our content policy."

    # Step 2: If safe, proceed with chat completion
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": user_message},
        ],
    )

    return response.choices[0].message.content


# Test with a safe message
print(safe_chat("What are some good books to read?"))
