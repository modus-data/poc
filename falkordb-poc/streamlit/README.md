# Schema Explorer - Streamlit App

Interactive schema exploration tool that uses FalkorDB knowledge graph with text and vector search, combined with GPT-OSS-20B for intelligent entity extraction and table selection.

## Data Pipeline (Migration Script)

Before using this app, you need to populate FalkorDB with schema metadata. The `src/index.ts` script handles this:

### What it does

1. **Fetches from ClickHouse**: Pulls Snowflake context items (schema metadata, table/column descriptions, sample values, column relations, queries)
2. **Creates Graph Nodes**:
   - `DatabaseSchema` - database + schema info
   - `Table` - with description embeddings for vector search
   - `Column` - with description embeddings for vector search
   - `SampleValue` - sample values for TEXT columns (for fulltext search)
   - `Synonym` - LLM-generated alternative names for tables
   - `Query` - historical SQL queries
3. **Creates Relationships**:
   - `CONTAINS` - DatabaseSchema → Table
   - `HAS_COLUMN` - Table → Column
   - `JOINS_WITH` - Table → Table (with join column metadata)
   - `HAS_SAMPLE` - Column → SampleValue
   - `AKA` - Table → Synonym
   - `SELECTS_ON` - Query → Table
4. **Creates Indexes**: Property indexes, fulltext indexes (names, sample values), and vector indexes (description embeddings)

### Running the migration

```bash
cd falkordb-poc
npm install
npm run migrate
```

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
falkordb-poc/
├── src/
│   └── index.ts       # Migration script (ClickHouse → FalkorDB)
├── streamlit/
│   ├── app.py         # Main Streamlit application
│   ├── retrieval.py   # 6-step retrieval algorithm
│   ├── prompts.py     # NER and table selection prompts
│   ├── graph_viz.py   # Interactive graph visualization
│   └── requirements.txt
└── data/
    └── tpch.sql       # Sample schema
```

## Graph Ontology

```
DatabaseSchema ──CONTAINS──► Table ──HAS_COLUMN──► Column ──HAS_SAMPLE──► SampleValue
                               │
                               ├──AKA──► Synonym
                               │
                               └──JOINS_WITH──► Table
                               
Query ──SELECTS_ON──► Table
```


## Features

- Interactive graph visualization of selected schema
- Color-coded nodes (green = selected, grey = connecting)
- Tooltips showing why each table was selected
- Expandable column details per table
- Join relationship visualization
