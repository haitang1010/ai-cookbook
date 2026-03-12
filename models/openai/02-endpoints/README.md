# OpenAI API Endpoints

This section covers the most commonly used OpenAI API endpoints beyond basic chat completions. Each example demonstrates a different endpoint with practical use cases.

## What we will cover

1. **Chat Completions** - The core endpoint for text generation with system/user/assistant messages
2. **Embeddings** - Convert text into vector representations for semantic search and similarity
3. **Moderations** - Classify text for harmful content across multiple categories

## Endpoints Overview

### Chat Completions (`/v1/chat/completions`)

The most commonly used endpoint. Generates text responses given a conversation history. Supports system messages, multi-turn conversations, temperature control, and tool calling.

### Embeddings (`/v1/embeddings`)

Converts text into numerical vector representations. These vectors capture semantic meaning and can be used for:
- Semantic search
- Clustering
- Recommendations
- Anomaly detection

### Moderations (`/v1/moderations`)

A free endpoint that classifies text against OpenAI's content policy categories including:
- Hate speech
- Self-harm
- Violence
- Sexual content

Useful as a safety layer in applications that process user-generated content.

## Resources

- [OpenAI API Reference](https://platform.openai.com/docs/api-reference)
- [OpenAI Cookbook](https://cookbook.openai.com/)
