# Modus POC Repository

This repository contains proof-of-concept projects and experiments for Modus. Each POC is self-contained in its own directory with dedicated documentation.

## Prerequisites

Before running any POC, ensure you have the following installed:

- **Node.js** and **npm** (v18 or higher recommended)
- **Python 3** (v3.9 or higher recommended)
- **Docker** (required for some POCs)

## Environment Configuration

Most POCs require environment variables to be configured. Create a `.env` file at the root of this repository:

```bash
# Copy from the modes/infra/.env file
cp /path/to/modes/infra/.env .env
```

Individual POCs may have additional environment variable requirements documented in their respective READMEs.

## Current POCs

### 1. FalkorDB Knowledge Graph + Vector Search

**Location**: `falkordb-poc/`

A proof-of-concept implementation demonstrating how to use **FalkorDB** (a graph database) combined with **vector embeddings** for intelligent agent context retrieval. This POC:

- Migrates Snowflake schema metadata from ClickHouse into a FalkorDB graph
- Creates relationships between databases, schemas, tables, and columns
- Generates and indexes vector embeddings for semantic search capabilities
- Provides a Streamlit visualization interface for exploring the knowledge graph
- Enables hybrid search: graph traversal + semantic similarity

**Use Case**: Enables AI agents to understand and query database schemas intelligently by combining structured graph relationships with semantic vector search.

**Key Technologies**:
- FalkorDB (Graph Database)
- OpenAI Embeddings (text-embedding-3-small)
- TypeScript migration scripts
- Streamlit visualization
- ClickHouse as data source

📖 **[Full Documentation](./falkordb-poc/README.md)**

## Getting Started

Each POC has its own setup and usage instructions. Navigate to the POC directory and refer to its README:

```bash
cd falkordb-poc/
cat README.md
```

## Repository Structure

```
poc/
├── .env                    # Environment variables (copy from modes/infra/.env)
├── README.md              # This file
└── falkordb-poc/          # FalkorDB Knowledge Graph POC
    ├── src/               # TypeScript migration scripts
    ├── streamlit/         # Python visualization app
    ├── package.json       # Node.js dependencies
    └── README.md          # POC-specific documentation
```

## Adding New POCs

When adding a new POC to this repository:

1. Create a new directory at the root level
2. Include a comprehensive README.md with:
   - Overview and use case
   - Prerequisites
   - Installation steps
   - Usage examples
   - Configuration details
3. Update this main README with a summary and link
4. Document any required environment variables

## Support

For questions or issues with specific POCs, refer to their individual documentation or reach out to the Modus engineering team.
