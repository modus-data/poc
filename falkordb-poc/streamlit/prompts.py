"""
LLM Prompts for Schema Retrieval

Contains prompts for:
1. Named Entity Recognition (NER) - extracting entities from user queries
2. Table Selection - filtering candidate tables to relevant subset
"""

# =============================================================================
# NER Prompt - Extract entities from user query
# =============================================================================

NER_SYSTEM_PROMPT = """You are an entity extraction expert. Your ONLY job is to extract relevant entities from user queries.

RULES:
1. Extract NOUNS that could be table names, column names, or data values
2. ALWAYS return a valid JSON array with at least 1 entity
3. Return ONLY the JSON array - no explanation, no markdown, no extra text
4. If the query is too vague, extract the most relevant nouns

EXAMPLES:

Input: "Show me customer orders from the US in 2024"
Output: ["customer", "orders", "US", "2024"]

Input: "What is the average revenue per product category?"
Output: ["revenue", "product", "category"]

Input: "List all countries in Europe with population over 10 million"
Output: ["countries", "Europe", "population"]

CRITICAL: Your response must be ONLY a JSON array like ["entity1", "entity2"]. Nothing else."""


def build_ner_prompt(user_query: str) -> str:
    """Build the user prompt for NER extraction."""
    return f"""Extract entities from this query: "{user_query}"

Return ONLY a JSON array (no explanation):"""


# =============================================================================
# Table Selection Prompt - Filter candidate tables
# =============================================================================

TABLE_SELECTION_SYSTEM_PROMPT = """You are a database expert helping to select the most relevant tables for answering a user's question.

You will be given:
1. The user's original question
2. A list of candidate tables with reasons why they were identified
3. Connecting tables that join the candidate tables

Your task is to select ONLY the tables that are truly necessary to answer the question.
Be conservative - only include tables that directly contribute to answering the question.
Include connecting tables only if they are necessary to join relevant tables.

Return ONLY a JSON array of table names (full qualified names), nothing else.
If no tables are relevant, return an empty array []."""


def build_table_selection_prompt(
    user_query: str,
    candidate_tables: dict[str, list[str]],
    connecting_tables: list[str]
) -> str:
    """Build the user prompt for table selection."""
    # Format candidate tables with reasons
    candidates_str = "\n".join([
        f"- {table}: {', '.join(reasons)}"
        for table, reasons in candidate_tables.items()
    ])
    
    # Format connecting tables
    connecting_str = ", ".join(connecting_tables) if connecting_tables else "None"
    
    return f"""User Question: "{user_query}"

Candidate Tables (with reasons why they were identified):
{candidates_str}

Connecting Tables (tables that can join the candidates):
{connecting_str}

Select the tables needed to answer the question. Return a JSON array of table names."""
