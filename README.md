# RAG-cli
A command line tool to ask questions about "The Matrix Trilogy" movies.

## Prerequisites
- `.env` file configured based on `.env.example`.

## Setup

### 1. Initial configuration

1. Copy the `.env.example` file to `.env`:

   ```bash
   cp .env.example .env
   ```
2. Edit `.env` with your Gemini Api Key

### 2. Install dependencies and run the application

1. Install dependencies
```bash
   npm i
```
2. Run application
```bash
   node rag-cli.js
```

### 3. Run some commands

1. Load the movie data, process, and create the vector index.
```bash
   node rag-cli.js index
```

2. Query the existing vector index with a question.
```bash
   node rag-cli.js query 'Do you know something about "The Matrix" movie?'
```
