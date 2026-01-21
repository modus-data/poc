# FalkorDB Context Items POC

POC script that pulls Snowflake context items from ClickHouse and stores them in FalkorDB.

## Prerequisites

- ClickHouse running on localhost:8123
- FalkorDB running on localhost:6379
- Context items populated for org "test"
- Python 3 (for Streamlit app)
- Docker (for FalkorDB)

## Installation

```bash
npm install
npm run setup  # Creates .venv and installs Python dependencies
```

## Usage

### Start FalkorDB

```bash
npm run falkordb:start  # Pulls image and runs FalkorDB (Redis on 6379, UI on 3001)
```

### Run Migration

```bash
npm run migrate  # Migrates data and opens FalkorDB UI in browser
```

### Run Streamlit App

```bash
npm run streamlit  # Runs the Streamlit visualization app
```

## Available Scripts

| Script | Description |
|--------|-------------|
| `npm run setup` | Creates `.venv` and installs Python dependencies from `streamlit/requirements.txt` |
| `npm run falkordb:pull` | Pulls the FalkorDB docker image |
| `npm run falkordb:start` | Pulls and runs FalkorDB (Redis: 6379, UI: 3001) |
| `npm run migrate` | Runs migration script and opens browser to FalkorDB UI |
| `npm run streamlit` | Runs the Streamlit app |
| `npm run build` | Compiles TypeScript |

## Configuration

Environment variables (can be set in `.env` file):

| Variable | Default | Description |
|----------|---------|-------------|
| `ORG_ID` | `org_37FZqhqiTZd9w6Nef1wOLNE8jwu` | Organization ID to pull context items for |
| `CLICKHOUSE_HOST` | `http://localhost:8123` | ClickHouse host URL |
| `CLICKHOUSE_DATABASE` | `modus` | ClickHouse database name |
| `CLICKHOUSE_USER` | `default` | ClickHouse username |
| `CLICKHOUSE_PASSWORD` | (empty) | ClickHouse password |
| `FALKORDB_HOST` | `localhost` | FalkorDB host |
| `FALKORDB_PORT` | `6379` | FalkorDB port |
| `GRAPH_NAME` | `snowflake_context` | Name of the graph in FalkorDB |

## FalkorDB Graph Schema

### Nodes

- **DatabaseSchema**: `name`, `database`, `schema`, `tableCount`, `viewCount`
- **Table**: `name`, `fullName`, `database`, `schema`, `type`, `rowCount`, `columnCount`, `description`
- **Column**: `name`, `fullName`, `database`, `schema`, `tableName`, `dataType`, `isNullable`, `isPrimaryKey`, `description`, `sampleValues`

### Relationships

- `(DatabaseSchema)-[:CONTAINS]->(Table)`
- `(Table)-[:HAS_COLUMN]->(Column)`

## Query Examples

After running the migration, you can query the graph using redis-cli (via docker):

```bash
# Via docker exec (FalkorDB container)
docker exec <container_name> redis-cli GRAPH.QUERY snowflake_context "<query>"

# List all tables
GRAPH.QUERY snowflake_context "MATCH (t:Table) RETURN t.name LIMIT 10"

# Get columns for a table
GRAPH.QUERY snowflake_context "MATCH (t:Table)-[:HAS_COLUMN]->(c) WHERE t.name = 'ORDERS' RETURN c.name, c.dataType"

# Find tables with descriptions
GRAPH.QUERY snowflake_context "MATCH (t:Table) WHERE t.description <> '' RETURN t.name, t.description"
```

## Vector Search

The migration creates **vector indexes** on Table and Column description embeddings using OpenAI's `text-embedding-3-small` (512 dimensions).

### Indexes Created

| Index | Label | Property | Dimensions |
|-------|-------|----------|------------|
| table_description_vector | Table | descriptionEmbedding | 512 |
| column_description_vector | Column | descriptionEmbedding | 512 |

### Vector Search Queries

To perform semantic search, you need to:
1. Generate an embedding for your query text using the same model
2. Use FalkorDB's vector search syntax

```cypher
# Vector search for similar tables (requires query vector)
CALL db.idx.vector.queryNodes('Table', 'descriptionEmbedding', $queryVector, 5)
YIELD node, score
RETURN node.name, node.description, score
ORDER BY score DESC

# Vector search for similar columns
CALL db.idx.vector.queryNodes('Column', 'descriptionEmbedding', $queryVector, 10)
YIELD node, score
RETURN node.name, node.tableName, node.description, score
ORDER BY score DESC
```

### Programmatic Vector Search Example

```typescript
import OpenAI from 'openai';
import { FalkorDB } from 'falkordb';

// Generate query embedding
const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });
const response = await openai.embeddings.create({
  model: 'text-embedding-3-small',
  input: 'tables containing customer information',
  dimensions: 512,
});
const queryVector = response.data[0].embedding;

// Search FalkorDB
const db = await FalkorDB.connect({ socket: { host: 'localhost', port: 6379 } });
const graph = db.selectGraph('snowflake_context');

const result = await graph.query(
  `CALL db.idx.vector.queryNodes('Table', 'descriptionEmbedding', vecf32($vec), 5)
   YIELD node, score
   RETURN node.name, node.description, score`,
  { params: { vec: queryVector } }
);
```
