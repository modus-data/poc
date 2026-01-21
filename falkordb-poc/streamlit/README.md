# Schema Explorer - Streamlit App

Interactive schema exploration tool that uses FalkorDB knowledge graph with text and vector search, combined with GPT-OSS-20B for intelligent entity extraction and table selection.

## Prerequisites

- FalkorDB running on localhost:6379 with populated schema graph
- OpenRouter API key (for GPT-OSS-20B)
- OpenAI API key (for embeddings)

## Installation

```bash
cd falkordb-poc/streamlit
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file or set these environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `FALKORDB_HOST` | `localhost` | FalkorDB host |
| `FALKORDB_PORT` | `6379` | FalkorDB port |
| `GRAPH_NAME` | `snowflake_context` | Name of the graph in FalkorDB |
| `OPENROUTER_API_KEY` | - | OpenRouter API key for GPT-OSS-20B |
| `OPENAI_API_KEY` | - | OpenAI API key for embeddings |

## Usage

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

## Algorithm

The app implements a 6-step retrieval algorithm:

1. **NER**: Extract entities from user query using GPT-OSS-20B
2. **Parallel Lookups**: For each entity:
   - Fulltext search on table names, column names, sample values
   - Vector search on table/column descriptions
3. **Union**: Merge results into table -> reasons map
4. **Graph Traversal**: Find connecting tables via JOINS_WITH
5. **LLM Filter**: Use GPT-OSS-20B to select relevant subset
6. **Column Selection**: Get all columns for small tables, top 10 via vector search for large ones

## Architecture

```
streamlit/
  app.py           # Main Streamlit application
  retrieval.py     # 6-step retrieval algorithm
  prompts.py       # NER and table selection prompts
  graph_viz.py     # Interactive graph visualization
  requirements.txt # Python dependencies
```


## Features

- Interactive graph visualization of selected schema
- Color-coded nodes (green = selected, grey = connecting)
- Tooltips showing why each table was selected
- Expandable column details per table
- Join relationship visualization
