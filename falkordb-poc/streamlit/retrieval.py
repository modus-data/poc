"""
Schema Retrieval Algorithm

Implements the 6-step retrieval algorithm:
1. NER with GPT-OSS-20B to extract entities from user query
2. Parallel lookups per entity (fulltext + vector search)
3. Union results into table -> reasons map
4. Graph traversal to find connecting tables via JOINS_WITH
5. LLM filter to select relevant subset of tables
6. Column selection (all for small tables, vector search for large ones)
"""

import json
import asyncio
import requests
import time
from dataclasses import dataclass, field
from typing import Optional
from concurrent.futures import ThreadPoolExecutor

from falkordb import FalkorDB
from openai import OpenAI

from prompts import (
    NER_SYSTEM_PROMPT,
    build_ner_prompt,
    TABLE_SELECTION_SYSTEM_PROMPT,
    build_table_selection_prompt,
)


@dataclass
class EntityLookupResult:
    """Results from looking up a single entity."""
    entity: str
    table_matches: list[str]
    column_matches: list[dict]
    value_matches: list[dict]
    synonym_matches: list[dict]  # Tables matched via synonym
    vector_table_matches: list[dict]
    vector_column_matches: list[dict]


@dataclass
class StepTimings:
    """Timing information for each step of the retrieval algorithm."""
    ner_extraction_ms: float = 0.0
    entity_lookups_ms: float = 0.0
    # Step 2 breakdown
    embedding_ms: float = 0.0  # Time to generate embeddings
    search_ms: float = 0.0  # Time for fulltext + vector searches
    graph_traversal_ms: float = 0.0
    llm_filter_ms: float = 0.0
    column_selection_ms: float = 0.0
    total_ms: float = 0.0


@dataclass
class RetrievalResult:
    """Result of the schema retrieval algorithm."""
    query: str
    entities: list[str]
    selected_tables: list[str]
    connecting_tables: list[str]
    table_reasons: dict[str, list[str]]
    table_columns: dict[str, list[dict]]
    joins: list[tuple[str, str, list[str]]]  # (table1, table2, join_columns)
    
    # Intermediate results for visualization
    entity_lookups: list[EntityLookupResult] = field(default_factory=list)
    candidate_tables_before_filter: list[str] = field(default_factory=list)
    llm_filtered_tables: list[str] = field(default_factory=list)
    
    # Timing information
    timings: StepTimings = field(default_factory=StepTimings)


class SchemaRetriever:
    """
    Retrieves relevant schema fragments from FalkorDB based on user queries.
    """
    
    def __init__(
        self,
        falkordb_host: str = "localhost",
        falkordb_port: int = 6379,
        graph_name: str = "snowflake_context",
        openrouter_api_key: str = "",
        openai_api_key: str = "",  # Kept for backwards compatibility, but not used
        embedding_model: str = "openai/text-embedding-3-small",
        embedding_dimensions: int = 512,
        llm_model: str = "openai/gpt-oss-120b",
    ):
        self.graph_name = graph_name
        self.embedding_model = embedding_model
        self.embedding_dimensions = embedding_dimensions
        self.llm_model = llm_model
        
        # Connect to FalkorDB
        self.falkordb = FalkorDB(host=falkordb_host, port=falkordb_port)
        self.graph = self.falkordb.select_graph(graph_name)
        
        # OpenRouter API key for both embeddings and LLM calls
        if not openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY must be set for embeddings and LLM calls")
        
        self.openrouter_api_key = openrouter_api_key
        
        # OpenRouter client for LLM calls
        self.llm_client = OpenAI(
            api_key=openrouter_api_key,
            base_url="https://openrouter.ai/api/v1",
        )
    
    def retrieve(self, query: str) -> RetrievalResult:
        """
        Main retrieval method implementing the 6-step algorithm.
        """
        timings = StepTimings()
        total_start = time.perf_counter()
        
        # Step 1: Extract entities using NER
        step_start = time.perf_counter()
        entities = self._extract_entities(query)
        timings.ner_extraction_ms = (time.perf_counter() - step_start) * 1000
        
        if not entities:
            timings.total_ms = (time.perf_counter() - total_start) * 1000
            return RetrievalResult(
                query=query,
                entities=[],
                selected_tables=[],
                connecting_tables=[],
                table_reasons={},
                table_columns={},
                joins=[],
                entity_lookups=[],
                candidate_tables_before_filter=[],
                llm_filtered_tables=[],
                timings=timings,
            )
        
        # Step 2: Parallel lookups per entity (with detailed results)
        step_start = time.perf_counter()
        table_reasons, entity_lookups, embedding_ms, search_ms = self._lookup_entities_detailed(entities, query)
        timings.entity_lookups_ms = (time.perf_counter() - step_start) * 1000
        timings.embedding_ms = embedding_ms
        timings.search_ms = search_ms
        
        if not table_reasons:
            timings.total_ms = (time.perf_counter() - total_start) * 1000
            return RetrievalResult(
                query=query,
                entities=entities,
                selected_tables=[],
                connecting_tables=[],
                table_reasons={},
                table_columns={},
                joins=[],
                entity_lookups=entity_lookups,
                candidate_tables_before_filter=[],
                llm_filtered_tables=[],
                timings=timings,
            )
        
        # Step 3: Union is already done in _lookup_entities
        candidate_tables = list(table_reasons.keys())
        
        # Step 4: Find connecting tables via JOINS_WITH
        step_start = time.perf_counter()
        connecting_tables, joins = self._find_connecting_tables(candidate_tables)
        timings.graph_traversal_ms = (time.perf_counter() - step_start) * 1000
        
        # Step 5: LLM filter to select relevant subset
        step_start = time.perf_counter()
        selected_tables = self._filter_tables_with_llm(
            query, table_reasons, connecting_tables
        )
        timings.llm_filter_ms = (time.perf_counter() - step_start) * 1000
        
        # Store LLM filtered result
        llm_filtered_tables = selected_tables.copy() if selected_tables else []
        
        # If LLM filtering fails, fall back to all candidates
        if not selected_tables:
            selected_tables = candidate_tables
        
        # Step 6: Column selection
        step_start = time.perf_counter()
        table_columns = self._select_columns(selected_tables, query)
        timings.column_selection_ms = (time.perf_counter() - step_start) * 1000
        
        # Filter joins to only include selected/connecting tables
        all_relevant = set(selected_tables) | set(connecting_tables)
        filtered_joins = [
            (t1, t2, cols) for t1, t2, cols in joins
            if t1 in all_relevant and t2 in all_relevant
        ]
        
        timings.total_ms = (time.perf_counter() - total_start) * 1000
        
        return RetrievalResult(
            query=query,
            entities=entities,
            selected_tables=selected_tables,
            connecting_tables=[t for t in connecting_tables if t not in selected_tables],
            table_reasons={t: table_reasons.get(t, []) for t in selected_tables},
            table_columns=table_columns,
            joins=filtered_joins,
            entity_lookups=entity_lookups,
            candidate_tables_before_filter=candidate_tables,
            llm_filtered_tables=llm_filtered_tables,
            timings=timings,
        )
    
    # =========================================================================
    # Step 1: NER - Extract entities from query
    # =========================================================================
    
    def _extract_entities(self, query: str, retry_count: int = 0, max_retries: int = 2) -> list[str]:
        """Extract entities from the user query using GPT-OSS-20B."""
        try:
            # Use slightly higher temperature for retry attempts
            temperature = 0.0 if retry_count == 0 else 0.3
            
            print(f"[NER] Attempt {retry_count + 1}/{max_retries + 1} with temperature={temperature}")
            
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": NER_SYSTEM_PROMPT},
                    {"role": "user", "content": build_ner_prompt(query)},
                ],
                temperature=temperature,
                max_tokens=200,
            )
            
            # Debug: Log response details
            print(f"[NER] Response ID: {response.id}")
            print(f"[NER] Model: {response.model}")
            
            if not response.choices or len(response.choices) == 0:
                print(f"[NER] ERROR: Response has no choices!")
                if retry_count < max_retries:
                    print(f"[NER] Retrying... ({retry_count + 1}/{max_retries})")
                    return self._extract_entities(query, retry_count + 1, max_retries)
                return []
            
            message = response.choices[0].message
            finish_reason = response.choices[0].finish_reason
            print(f"[NER] Finish reason: {finish_reason}")
            
            content = message.content
            print(f"[NER] Content type: {type(content)}")
            
            if content is None:
                print(f"[NER] ERROR: Content is None!")
                # Check if there's a reasoning field
                if hasattr(message, 'reasoning') and message.reasoning:
                    print(f"[NER] Reasoning field present: {message.reasoning}")
                if retry_count < max_retries:
                    print(f"[NER] Retrying... ({retry_count + 1}/{max_retries})")
                    return self._extract_entities(query, retry_count + 1, max_retries)
                return []
            
            content = content.strip()
            print(f"[NER] Raw LLM response: '{content}' (length: {len(content)})")
            
            if not content:
                print(f"[NER] ERROR: Content is empty after stripping!")
                if retry_count < max_retries:
                    print(f"[NER] Retrying... ({retry_count + 1}/{max_retries})")
                    return self._extract_entities(query, retry_count + 1, max_retries)
                return []
            
            # Parse JSON array from response - try multiple extraction strategies
            entities = self._parse_json_array(content)
            if entities:
                print(f"[NER] Successfully extracted {len(entities)} entities: {entities}")
                return [str(e).strip() for e in entities if e and str(e).strip()]
            
            print(f"[NER] Failed to parse JSON from: {content}")
            if retry_count < max_retries:
                print(f"[NER] Retrying... ({retry_count + 1}/{max_retries})")
                return self._extract_entities(query, retry_count + 1, max_retries)
            
        except Exception as e:
            print(f"[NER] Error extracting entities: {e}")
            import traceback
            traceback.print_exc()
            
            if retry_count < max_retries:
                print(f"[NER] Retrying after exception... ({retry_count + 1}/{max_retries})")
                return self._extract_entities(query, retry_count + 1, max_retries)
        
        # Return empty list on failure - don't fall back to word splitting
        # as that produces nonsense entities
        print(f"[NER] All retry attempts exhausted, returning empty list")
        return []
    
    def _parse_json_array(self, content: str) -> Optional[list[str]]:
        """Try to extract a JSON array from LLM response using multiple strategies."""
        import re
        
        # Strategy 1: Direct parse
        try:
            result = json.loads(content)
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass
        
        # Strategy 2: Remove markdown code blocks
        cleaned = content
        if "```" in cleaned:
            # Remove ```json and ``` markers
            cleaned = re.sub(r'```(?:json)?\s*', '', cleaned)
            cleaned = cleaned.strip()
            try:
                result = json.loads(cleaned)
                if isinstance(result, list):
                    return result
            except json.JSONDecodeError:
                pass
        
        # Strategy 3: Find JSON array within text using regex
        # Look for [...] pattern
        match = re.search(r'\[[\s\S]*?\]', content)
        if match:
            try:
                result = json.loads(match.group())
                if isinstance(result, list):
                    return result
            except json.JSONDecodeError:
                pass
        
        # Strategy 4: Extract quoted strings if structured output failed
        # This handles cases like: entity1, "entity2", 'entity3'
        quoted_strings = re.findall(r'["\']([^"\']+)["\']', content)
        if quoted_strings and len(quoted_strings) >= 2:
            return quoted_strings
        
        return None
    
    # =========================================================================
    # Step 2: Parallel lookups per entity
    # =========================================================================
    
    def _lookup_entities_detailed(
        self, entities: list[str], query: str
    ) -> tuple[dict[str, list[str]], list[EntityLookupResult], float, float]:
        """
        For each entity, lookup in text and vector indexes IN PARALLEL.
        Returns a tuple of (table_reasons dict, list of EntityLookupResult, embedding_ms, search_ms).
        """
        table_reasons: dict[str, list[str]] = {}
        entity_lookups: list[EntityLookupResult] = []
        
        # Generate embeddings in parallel for query AND all entities
        embedding_start = time.perf_counter()
        
        with ThreadPoolExecutor(max_workers=min(len(entities) + 1, 10)) as executor:
            # Submit embedding generation for query and all entities in parallel
            query_future = executor.submit(self._generate_embedding, query)
            entity_futures = [
                executor.submit(self._generate_embedding, entity)
                for entity in entities
            ]
            
            # Collect results
            query_embedding = query_future.result()
            entity_embeddings = [f.result() for f in entity_futures]
        
        embedding_ms = (time.perf_counter() - embedding_start) * 1000
        
        # Now run searches in parallel using the pre-generated embeddings
        search_start = time.perf_counter()
        
        with ThreadPoolExecutor(max_workers=min(len(entities), 10)) as executor:
            futures = [
                executor.submit(
                    self._lookup_single_entity_detailed, 
                    entity, 
                    query_embedding,  # Query embedding for vector search
                    entity_embedding  # Entity embedding for entity-specific vector search
                )
                for entity, entity_embedding in zip(entities, entity_embeddings)
            ]
            
            # Collect results as they complete
            for future in futures:
                entity_result, lookup_details = future.result()
                entity_lookups.append(lookup_details)
                
                # Merge results into table_reasons
                for table, reasons in entity_result.items():
                    if table not in table_reasons:
                        table_reasons[table] = []
                    table_reasons[table].extend(reasons)
        
        search_ms = (time.perf_counter() - search_start) * 1000
        
        return table_reasons, entity_lookups, embedding_ms, search_ms
    
    def _lookup_single_entity_detailed(
        self, entity: str, query_embedding: list[float], entity_embedding: list[float] = None
    ) -> tuple[dict[str, list[str]], EntityLookupResult]:
        """
        Lookup a single entity across all indexes IN PARALLEL.
        Returns tuple of (table_reasons dict, EntityLookupResult for visualization).
        
        Args:
            entity: The entity text to search for
            query_embedding: Embedding of the full query for semantic search
            entity_embedding: Embedding of this specific entity (optional, for future use)
        """
        table_reasons: dict[str, list[str]] = {}
        
        # Use entity embedding if available, otherwise fall back to query embedding
        vector_embedding = entity_embedding if entity_embedding else query_embedding
        
        # Run all searches in parallel
        with ThreadPoolExecutor(max_workers=6) as executor:
            # Submit all search tasks
            future_table_matches = executor.submit(self._fulltext_search_tables, entity, 5)
            future_column_matches = executor.submit(self._fulltext_search_columns, entity, 5)
            future_value_matches = executor.submit(self._fulltext_search_values, entity, 5)
            future_synonym_matches = executor.submit(self._fulltext_search_synonyms, entity, 5)
            
            # Vector searches using entity-specific embedding
            future_vector_table_matches = None
            future_vector_column_matches = None
            if vector_embedding:
                future_vector_table_matches = executor.submit(self._vector_search_tables, vector_embedding, 1)
                future_vector_column_matches = executor.submit(self._vector_search_columns, vector_embedding, 1)
            
            # Collect results
            table_matches = future_table_matches.result()
            column_matches = future_column_matches.result()
            value_matches = future_value_matches.result()
            synonym_matches = future_synonym_matches.result()
            
            vector_table_matches = future_vector_table_matches.result() if future_vector_table_matches else []
            vector_column_matches = future_vector_column_matches.result() if future_vector_column_matches else []
        
        # Process table matches
        for table in table_matches:
            if table not in table_reasons:
                table_reasons[table] = []
            table_reasons[table].append(f"Table name matches '{entity}'")
        
        # Process column matches
        for col_info in column_matches:
            table = col_info.get("table_fullname")
            col_name = col_info.get("column_name")
            if table:
                if table not in table_reasons:
                    table_reasons[table] = []
                table_reasons[table].append(f"Column '{col_name}' matches '{entity}'")
        
        # Process value matches
        for val_info in value_matches:
            table = val_info.get("table_fullname")
            col_name = val_info.get("column_name")
            value = val_info.get("value")
            if table:
                if table not in table_reasons:
                    table_reasons[table] = []
                table_reasons[table].append(f"Value '{value}' in column '{col_name}'")
        
        # Process synonym matches
        for syn_info in synonym_matches:
            table = syn_info.get("table_fullname")
            synonym = syn_info.get("synonym")
            if table:
                if table not in table_reasons:
                    table_reasons[table] = []
                table_reasons[table].append(f"Synonym '{synonym}' matches '{entity}'")
        
        # Process vector table matches
        for table_info in vector_table_matches:
            table = table_info.get("fullName")
            if table:
                if table not in table_reasons:
                    table_reasons[table] = []
                table_reasons[table].append(f"Table description similar to query")
        
        # Process vector column matches
        for col_info in vector_column_matches:
            table = col_info.get("table_fullname")
            col_name = col_info.get("column_name")
            if table:
                if table not in table_reasons:
                    table_reasons[table] = []
                table_reasons[table].append(f"Column '{col_name}' description similar")
        
        # Build EntityLookupResult for visualization
        lookup_result = EntityLookupResult(
            entity=entity,
            table_matches=table_matches,
            column_matches=column_matches,
            value_matches=value_matches,
            synonym_matches=synonym_matches,
            vector_table_matches=vector_table_matches,
            vector_column_matches=vector_column_matches,
        )
        
        return table_reasons, lookup_result
    
    # =========================================================================
    # Step 4: Find connecting tables via JOINS_WITH
    # =========================================================================
    
    def _find_connecting_tables(
        self, candidate_tables: list[str]
    ) -> tuple[list[str], list[tuple[str, str, list[str]]]]:
        """
        Find tables that connect the candidate tables via JOINS_WITH relationships.
        Returns (connecting_tables, joins).
        """
        if len(candidate_tables) < 2:
            return [], []
        
        connecting_tables = set()
        joins: list[tuple[str, str, list[str]]] = []
        
        # Query for direct JOINS_WITH between candidate tables
        try:
            query = """
                MATCH (t1:Table)-[r:JOINS_WITH]-(t2:Table)
                WHERE t1.fullName IN $tables AND t2.fullName IN $tables
                RETURN t1.fullName as t1, t2.fullName as t2, r.joinColumns as joinCols
            """
            result = self.graph.query(query, params={"tables": candidate_tables})
            
            for row in result.result_set:
                t1, t2, join_cols = row[0], row[1], row[2] or []
                joins.append((t1, t2, join_cols))
        except Exception as e:
            print(f"Error finding direct joins: {e}")
        
        # Query for tables that connect candidate tables (1-hop)
        try:
            query = """
                MATCH (t1:Table)-[r1:JOINS_WITH]-(bridge:Table)-[r2:JOINS_WITH]-(t2:Table)
                WHERE t1.fullName IN $tables 
                  AND t2.fullName IN $tables 
                  AND t1 <> t2
                  AND NOT bridge.fullName IN $tables
                RETURN DISTINCT bridge.fullName as bridge,
                       t1.fullName as t1, t2.fullName as t2,
                       r1.joinColumns as join1, r2.joinColumns as join2
                LIMIT 10
            """
            result = self.graph.query(query, params={"tables": candidate_tables})
            
            for row in result.result_set:
                bridge, t1, t2 = row[0], row[1], row[2]
                join1, join2 = row[3] or [], row[4] or []
                
                connecting_tables.add(bridge)
                joins.append((t1, bridge, join1))
                joins.append((bridge, t2, join2))
        except Exception as e:
            print(f"Error finding bridge tables: {e}")
        
        return list(connecting_tables), joins
    
    # =========================================================================
    # Step 5: LLM filter to select relevant tables
    # =========================================================================
    
    def _filter_tables_with_llm(
        self,
        query: str,
        table_reasons: dict[str, list[str]],
        connecting_tables: list[str]
    ) -> list[str]:
        """Use GPT-OSS-20B to filter candidate tables to relevant subset."""
        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": TABLE_SELECTION_SYSTEM_PROMPT},
                    {"role": "user", "content": build_table_selection_prompt(
                        query, table_reasons, connecting_tables
                    )},
                ],
                temperature=0.3,
                max_tokens=500,
            )
            
            content = response.choices[0].message.content.strip()
            
            # Parse JSON array from response
            if content.startswith("```"):
                content = content.replace("```json", "").replace("```", "").strip()
            
            selected = json.loads(content)
            if isinstance(selected, list):
                # Filter to only include tables that were in our candidates
                valid_tables = set(table_reasons.keys()) | set(connecting_tables)
                return [t for t in selected if t in valid_tables]
            
        except Exception as e:
            print(f"Error filtering tables with LLM: {e}")
        
        # Fallback: return all candidate tables
        return list(table_reasons.keys())
    
    # =========================================================================
    # Step 6: Column selection
    # =========================================================================
    
    def _select_columns(
        self, tables: list[str], query: str
    ) -> dict[str, list[dict]]:
        """
        Select columns for each table.
        - Tables with <= 10 columns: return all
        - Larger tables: vector search on column descriptions
        """
        table_columns: dict[str, list[dict]] = {}
        query_embedding = self._generate_embedding(query)
        
        for table in tables:
            columns = self._get_table_columns(table)
            
            if len(columns) <= 10:
                table_columns[table] = columns
            else:
                # Vector search to find most relevant columns
                if query_embedding:
                    relevant_cols = self._vector_search_table_columns(
                        table, query_embedding, limit=10
                    )
                    if relevant_cols:
                        table_columns[table] = relevant_cols
                    else:
                        table_columns[table] = columns[:10]
                else:
                    table_columns[table] = columns[:10]
        
        return table_columns
    
    # =========================================================================
    # FalkorDB Query Helpers
    # =========================================================================
    
    def _fulltext_search_tables(self, search_term: str, limit: int = 5) -> list[str]:
        """Search tables by name using fulltext index."""
        try:
            # FalkorDB fulltext search syntax: (label, query) - 2 arguments only
            query = """
                CALL db.idx.fulltext.queryNodes('Table', $term)
                YIELD node
                RETURN node.fullName
                LIMIT $limit
            """
            result = self.graph.query(query, params={"term": search_term, "limit": limit})
            return [row[0] for row in result.result_set if row[0]]
        except Exception as e:
            print(f"Fulltext search tables error: {e}")
            # Fallback: simple CONTAINS search
            try:
                query = """
                    MATCH (t:Table)
                    WHERE toLower(t.name) CONTAINS toLower($term)
                    RETURN t.fullName
                    LIMIT $limit
                """
                result = self.graph.query(query, params={"term": search_term, "limit": limit})
                return [row[0] for row in result.result_set if row[0]]
            except:
                return []
    
    def _fulltext_search_columns(
        self, search_term: str, limit: int = 5
    ) -> list[dict]:
        """Search columns by name using fulltext index."""
        try:
            # FalkorDB fulltext search syntax: (label, query) - 2 arguments only
            query = """
                CALL db.idx.fulltext.queryNodes('Column', $term)
                YIELD node
                MATCH (t:Table)-[:HAS_COLUMN]->(node)
                RETURN t.fullName as table_fullname, node.name as column_name, node.dataType as data_type
                LIMIT $limit
            """
            result = self.graph.query(query, params={"term": search_term, "limit": limit})
            return [
                {"table_fullname": row[0], "column_name": row[1], "data_type": row[2]}
                for row in result.result_set if row[0]
            ]
        except Exception as e:
            print(f"Fulltext search columns error: {e}")
            # Fallback
            try:
                query = """
                    MATCH (t:Table)-[:HAS_COLUMN]->(c:Column)
                    WHERE toLower(c.name) CONTAINS toLower($term)
                    RETURN t.fullName as table_fullname, c.name as column_name, c.dataType as data_type
                    LIMIT $limit
                """
                result = self.graph.query(query, params={"term": search_term, "limit": limit})
                return [
                    {"table_fullname": row[0], "column_name": row[1], "data_type": row[2]}
                    for row in result.result_set if row[0]
                ]
            except:
                return []
    
    def _fulltext_search_values(
        self, search_term: str, limit: int = 5
    ) -> list[dict]:
        """Search sample values using fulltext index."""
        try:
            # FalkorDB fulltext search syntax: (label, query) - 2 arguments only
            query = """
                CALL db.idx.fulltext.queryNodes('SampleValue', $term)
                YIELD node
                MATCH (c:Column)-[:HAS_SAMPLE]->(node)
                MATCH (t:Table)-[:HAS_COLUMN]->(c)
                RETURN t.fullName as table_fullname, c.name as column_name, node.value as value
                LIMIT $limit
            """
            result = self.graph.query(query, params={"term": search_term, "limit": limit})
            return [
                {"table_fullname": row[0], "column_name": row[1], "value": row[2]}
                for row in result.result_set if row[0]
            ]
        except Exception as e:
            print(f"Fulltext search values error: {e}")
            # Fallback
            try:
                query = """
                    MATCH (t:Table)-[:HAS_COLUMN]->(c:Column)-[:HAS_SAMPLE]->(sv:SampleValue)
                    WHERE toLower(sv.value) CONTAINS toLower($term)
                    RETURN t.fullName as table_fullname, c.name as column_name, sv.value as value
                    LIMIT $limit
                """
                result = self.graph.query(query, params={"term": search_term, "limit": limit})
                return [
                    {"table_fullname": row[0], "column_name": row[1], "value": row[2]}
                    for row in result.result_set if row[0]
                ]
            except:
                return []
    
    def _fulltext_search_synonyms(
        self, search_term: str, limit: int = 5
    ) -> list[dict]:
        """Search table synonyms using fulltext index."""
        try:
            # FalkorDB fulltext search syntax: (label, query) - 2 arguments only
            query = """
                CALL db.idx.fulltext.queryNodes('Synonym', $term)
                YIELD node
                MATCH (t:Table)-[:AKA]->(node)
                RETURN t.fullName as table_fullname, node.name as synonym
                LIMIT $limit
            """
            result = self.graph.query(query, params={"term": search_term, "limit": limit})
            return [
                {"table_fullname": row[0], "synonym": row[1]}
                for row in result.result_set if row[0]
            ]
        except Exception as e:
            print(f"Fulltext search synonyms error: {e}")
            # Fallback: simple CONTAINS search
            try:
                query = """
                    MATCH (t:Table)-[:AKA]->(s:Synonym)
                    WHERE toLower(s.name) CONTAINS toLower($term)
                    RETURN t.fullName as table_fullname, s.name as synonym
                    LIMIT $limit
                """
                result = self.graph.query(query, params={"term": search_term, "limit": limit})
                return [
                    {"table_fullname": row[0], "synonym": row[1]}
                    for row in result.result_set if row[0]
                ]
            except:
                return []
    
    def _vector_search_tables(
        self, embedding: list[float], limit: int = 1
    ) -> list[dict]:
        """Vector search on table descriptions."""
        try:
            # FalkorDB vector search syntax: (label, property, k, vector)
            query = """
                CALL db.idx.vector.queryNodes('Table', 'descriptionEmbedding', $limit, vecf32($vec))
                YIELD node, score
                RETURN node.fullName as fullName, node.name as name, node.description as description, score
            """
            result = self.graph.query(query, params={"vec": embedding, "limit": limit})
            return [
                {
                    "fullName": row[0],
                    "name": row[1],
                    "description": row[2],
                    "score": row[3]
                }
                for row in result.result_set if row[0]
            ]
        except Exception as e:
            print(f"Vector search tables error: {e}")
            return []
    
    def _vector_search_columns(
        self, embedding: list[float], limit: int = 1
    ) -> list[dict]:
        """Vector search on column descriptions."""
        try:
            # FalkorDB vector search syntax: (label, property, k, vector)
            query = """
                CALL db.idx.vector.queryNodes('Column', 'descriptionEmbedding', $limit, vecf32($vec))
                YIELD node, score
                MATCH (t:Table)-[:HAS_COLUMN]->(node)
                RETURN t.fullName as table_fullname, node.name as column_name, 
                       node.description as description, score
            """
            result = self.graph.query(query, params={"vec": embedding, "limit": limit})
            return [
                {
                    "table_fullname": row[0],
                    "column_name": row[1],
                    "description": row[2],
                    "score": row[3]
                }
                for row in result.result_set if row[0]
            ]
        except Exception as e:
            print(f"Vector search columns error: {e}")
            return []
    
    def _vector_search_table_columns(
        self, table_fullname: str, embedding: list[float], limit: int = 10
    ) -> list[dict]:
        """Vector search columns for a specific table."""
        try:
            # First get all column IDs for this table, then vector search among them
            # FalkorDB doesn't support filtered vector search, so we do a broader search
            # and filter in results
            # FalkorDB vector search syntax: (label, property, k, vector)
            query = """
                CALL db.idx.vector.queryNodes('Column', 'descriptionEmbedding', 50, vecf32($vec))
                YIELD node, score
                MATCH (t:Table)-[:HAS_COLUMN]->(node)
                WHERE t.fullName = $table
                RETURN node.name as name, node.dataType as dataType, 
                       node.description as description, score
                ORDER BY score DESC
                LIMIT $limit
            """
            result = self.graph.query(
                query, 
                params={"vec": embedding, "table": table_fullname, "limit": limit}
            )
            return [
                {
                    "name": row[0],
                    "dataType": row[1],
                    "description": row[2],
                    "score": row[3]
                }
                for row in result.result_set if row[0]
            ]
        except Exception as e:
            print(f"Vector search table columns error: {e}")
            return []
    
    def _get_table_columns(self, table_fullname: str) -> list[dict]:
        """Get all columns for a table."""
        try:
            query = """
                MATCH (t:Table {fullName: $table})-[:HAS_COLUMN]->(c:Column)
                RETURN c.name as name, c.dataType as dataType, c.description as description
                ORDER BY c.name
            """
            result = self.graph.query(query, params={"table": table_fullname})
            return [
                {
                    "name": row[0],
                    "dataType": row[1],
                    "description": row[2]
                }
                for row in result.result_set if row[0]
            ]
        except Exception as e:
            print(f"Get table columns error: {e}")
            return []
    
    # =========================================================================
    # Embedding Generation
    # =========================================================================
    
    def _generate_embedding(self, text: str) -> list[float]:
        """Generate embedding for a single text using OpenRouter API."""
        if not text or not text.strip():
            return []
        
        try: 
            response = requests.post(
                "https://openrouter.ai/api/v1/embeddings",
                headers={
                    "Authorization": f"Bearer {self.openrouter_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.embedding_model,
                    "input": text,
                    "dimensions": self.embedding_dimensions,
                },
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
            return data["data"][0]["embedding"]
        except Exception as e:
            print(f"Error generating embedding: {e}")
            return []
    
    def _generate_embeddings_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for multiple texts in a single batch API call.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            List of embeddings in the same order as input texts
        """
        if not texts:
            return []
        
        # Filter out empty texts but keep track of their positions
        valid_texts = []
        valid_indices = []
        for i, text in enumerate(texts):
            if text and text.strip():
                valid_texts.append(text)
                valid_indices.append(i)
        
        if not valid_texts:
            return [[] for _ in texts]
        
        try:
            response = requests.post(
                "https://openrouter.ai/api/v1/embeddings",
                headers={
                    "Authorization": f"Bearer {self.openrouter_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.embedding_model,
                    "input": valid_texts,  # Batch input
                    "dimensions": self.embedding_dimensions,
                },
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
            
            # Build result array with embeddings in correct positions
            result = [[] for _ in texts]
            for i, valid_idx in enumerate(valid_indices):
                result[valid_idx] = data["data"][i]["embedding"]
            
            return result
        except Exception as e:
            print(f"Error generating batch embeddings: {e}")
            # Fallback to individual calls
            print("Falling back to individual embedding calls...")
            return [self._generate_embedding(text) for text in texts]