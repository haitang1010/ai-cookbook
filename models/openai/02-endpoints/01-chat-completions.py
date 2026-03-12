from openai import OpenAI

client = OpenAI()

# --------------------------------------------------------------
# Basic chat completion
# --------------------------------------------------------------

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"},
    ],
)

print(response.choices[0].message.content)

# --------------------------------------------------------------
# Multi-turn conversation
# --------------------------------------------------------------

messages = [
    {"role": "system", "content": "You are a helpful math tutor."},
    {"role": "user", "content": "What is 25 * 4?"},
    {"role": "assistant", "content": "25 * 4 = 100"},
    {"role": "user", "content": "Now divide that by 5."},
]

response = client.chat.completions.create(
    model="gpt-4o",
    messages=messages,
)

print(response.choices[0].message.content)

# --------------------------------------------------------------
# Adjusting temperature for creativity vs. determinism
# --------------------------------------------------------------

# Low temperature (more deterministic)
response_low = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Write a one-line poem about the sea."}],
    temperature=0.2,
)

print("Low temperature:", response_low.choices[0].message.content)

# High temperature (more creative)
response_high = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Write a one-line poem about the sea."}],
    temperature=1.2,
)

print("High temperature:", response_high.choices[0].message.content)

# --------------------------------------------------------------
# Limiting output with max_tokens
# --------------------------------------------------------------

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Explain quantum computing."}],
    max_tokens=50,
)

print(response.choices[0].message.content)
print(f"Finish reason: {response.choices[0].finish_reason}")  # "length" if cut off
