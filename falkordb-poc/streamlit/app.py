#!/usr/bin/env python3
"""
Schema Retrieval Streamlit App

This app takes a user query, runs a multi-step retrieval algorithm using 
FalkorDB's text/vector indexes and GPT-OSS-20B for NER and filtering,
then displays the relevant schema subgraph interactively.

Usage:
    cd falkordb-poc/streamlit
    pip install -r requirements.txt
    streamlit run app.py
"""

import streamlit as st
from dotenv import load_dotenv
import os
from pathlib import Path

# Load environment variables from multiple locations
script_dir = Path(__file__).parent.resolve()
load_dotenv(script_dir / ".env")  # Local .env
load_dotenv(script_dir.parent / ".env")  # falkordb-poc/.env
load_dotenv(script_dir.parent.parent / ".env")  # ../.env for OPENROUTER_API_KEY

from retrieval import SchemaRetriever, RetrievalResult, StepTimings
from graph_viz import render_schema_graph

# Page config
st.set_page_config(
    page_title="Schema Explorer",
    page_icon="🔍",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .step-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        margin: 1rem 0 0.5rem 0;
        font-weight: 600;
    }
    .step-content {
        background: #f8f9fa;
        border-radius: 0 0 8px 8px;
        padding: 1rem;
        margin-bottom: 1rem;
        border-left: 3px solid #667eea;
    }
    .entity-tag {
        background: #e8f5e9;
        color: #2e7d32;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.9rem;
        margin-right: 0.5rem;
        display: inline-block;
        margin-bottom: 0.3rem;
        font-weight: 500;
    }
    .table-tag {
        background: #e3f2fd;
        color: #1565c0;
        padding: 0.2rem 0.6rem;
        border-radius: 4px;
        font-size: 0.85rem;
        margin-right: 0.5rem;
        display: inline-block;
        margin-bottom: 0.3rem;
    }
    .reason-tag {
        background: #fff3e0;
        color: #e65100;
        padding: 0.2rem 0.5rem;
        border-radius: 4px;
        font-size: 0.8rem;
        margin-right: 0.3rem;
        display: inline-block;
        margin-bottom: 0.2rem;
    }
    .match-card {
        background: white;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 0.8rem;
        margin-bottom: 0.5rem;
    }
    .match-type {
        font-size: 0.75rem;
        color: #666;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .selected-table {
        background: #4CAF50;
        color: white;
    }
    .connecting-table {
        background: #9E9E9E;
        color: white;
    }
    .filtered-out {
        background: #ffebee;
        color: #c62828;
        text-decoration: line-through;
    }
    .timing-badge {
        background: #f3e5f5;
        color: #7b1fa2;
        padding: 0.2rem 0.6rem;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-left: 0.5rem;
        display: inline-block;
    }
    .timing-fast {
        background: #e8f5e9;
        color: #2e7d32;
    }
    .timing-medium {
        background: #fff3e0;
        color: #e65100;
    }
    .timing-slow {
        background: #ffebee;
        color: #c62828;
    }
</style>
""", unsafe_allow_html=True)


def format_timing(ms: float) -> str:
    """Format timing with color-coded badge based on duration."""
    if ms < 100:
        css_class = "timing-badge timing-fast"
    elif ms < 1000:
        css_class = "timing-badge timing-medium"
    else:
        css_class = "timing-badge timing-slow"
    
    if ms >= 1000:
        return f'<span class="{css_class}">{ms/1000:.2f}s</span>'
    return f'<span class="{css_class}">{ms:.0f}ms</span>'


def display_step_1_ner(result: RetrievalResult):
    """Display Step 1: NER Entity Extraction."""
    timing_html = format_timing(result.timings.ner_extraction_ms)
    st.markdown(f'<div class="step-header">Step 1: Entity Extraction (NER) {timing_html}</div>', unsafe_allow_html=True)
    
    if result.entities:
        entities_html = "".join([
            f'<span class="entity-tag">{entity}</span>' 
            for entity in result.entities
        ])
        st.markdown(f'<div class="step-content">{entities_html}</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="step-content">No entities extracted</div>', unsafe_allow_html=True)


def display_step_2_lookups(result: RetrievalResult):
    """Display Step 2: Index Lookups per Entity."""
    total_timing_html = format_timing(result.timings.entity_lookups_ms)
    embedding_timing_html = format_timing(result.timings.embedding_ms)
    search_timing_html = format_timing(result.timings.search_ms)
    
    st.markdown(
        f'<div class="step-header">Step 2: Index Lookups per Entity {total_timing_html}</div>', 
        unsafe_allow_html=True
    )
    st.markdown(
        f'<div style="padding: 0.5rem 1rem; background: #f0f0f0; border-radius: 4px; margin-bottom: 0.5rem;">'
        f'Embeddings: {embedding_timing_html} | Searches: {search_timing_html}'
        f'</div>',
        unsafe_allow_html=True
    )
    
    for lookup in result.entity_lookups:
        with st.expander(f"Entity: **{lookup.entity}**", expanded=True):
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Fulltext Search Results:**")
                
                # Table name matches
                if lookup.table_matches:
                    st.markdown("*Table Names:*")
                    for table in lookup.table_matches:
                        short_name = table.split(".")[-1] if "." in table else table
                        st.markdown(f"- `{short_name}`")
                
                # Column name matches
                if lookup.column_matches:
                    st.markdown("*Column Names:*")
                    for col in lookup.column_matches[:5]:
                        table = col.get("table_fullname", "").split(".")[-1]
                        col_name = col.get("column_name", "")
                        st.markdown(f"- `{table}.{col_name}`")
                
                # Synonym matches
                if lookup.synonym_matches:
                    st.markdown("*Synonyms:*")
                    for syn in lookup.synonym_matches[:5]:
                        table = syn.get("table_fullname", "").split(".")[-1]
                        synonym = syn.get("synonym", "")
                        st.markdown(f"- `{synonym}` → {table}")
                
                # Value matches
                if lookup.value_matches:
                    st.markdown("*Sample Values:*")
                    for val in lookup.value_matches[:5]:
                        table = val.get("table_fullname", "").split(".")[-1]
                        col_name = val.get("column_name", "")
                        value = val.get("value", "")[:30]
                        st.markdown(f"- `{value}` in {table}.{col_name}")
            
            with col2:
                st.markdown("**Vector Search Results:**")
                
                # Vector table matches
                if lookup.vector_table_matches:
                    st.markdown("*Table Descriptions:*")
                    for match in lookup.vector_table_matches:
                        name = match.get("name", "")
                        score = match.get("score", 0)
                        desc = match.get("description", "")[:100]
                        st.markdown(f"- `{name}` (score: {score:.3f})")
                        if desc:
                            st.caption(desc)
                
                # Vector column matches
                if lookup.vector_column_matches:
                    st.markdown("*Column Descriptions:*")
                    for match in lookup.vector_column_matches:
                        table = match.get("table_fullname", "").split(".")[-1]
                        col_name = match.get("column_name", "")
                        score = match.get("score", 0)
                        st.markdown(f"- `{table}.{col_name}` (score: {score:.3f})")
            
            # Show if no matches
            if not any([lookup.table_matches, lookup.column_matches, 
                       lookup.value_matches, lookup.synonym_matches,
                       lookup.vector_table_matches, lookup.vector_column_matches]):
                st.info("No matches found for this entity")


def display_step_3_union(result: RetrievalResult):
    """Display Step 3: Union of Results."""
    st.markdown('<div class="step-header">Step 3: Union - Tables with Reasons</div>', unsafe_allow_html=True)
    
    # Get all table reasons (before filtering)
    all_reasons = {}
    for lookup in result.entity_lookups:
        for table in lookup.table_matches:
            if table not in all_reasons:
                all_reasons[table] = []
            all_reasons[table].append(f"Table name matches '{lookup.entity}'")
        for col in lookup.column_matches:
            table = col.get("table_fullname")
            if table:
                if table not in all_reasons:
                    all_reasons[table] = []
                all_reasons[table].append(f"Column matches '{lookup.entity}'")
        for syn in lookup.synonym_matches:
            table = syn.get("table_fullname")
            synonym = syn.get("synonym", "")
            if table:
                if table not in all_reasons:
                    all_reasons[table] = []
                all_reasons[table].append(f"Synonym '{synonym}' matches")
        for val in lookup.value_matches:
            table = val.get("table_fullname")
            if table:
                if table not in all_reasons:
                    all_reasons[table] = []
                all_reasons[table].append(f"Value matches '{lookup.entity}'")
        for match in lookup.vector_table_matches:
            table = match.get("fullName")
            if table:
                if table not in all_reasons:
                    all_reasons[table] = []
                all_reasons[table].append("Table description similar")
        for match in lookup.vector_column_matches:
            table = match.get("table_fullname")
            if table:
                if table not in all_reasons:
                    all_reasons[table] = []
                all_reasons[table].append("Column description similar")
    
    if all_reasons:
        st.markdown(f"**{len(all_reasons)} candidate tables found:**")
        for table, reasons in all_reasons.items():
            short_name = table.split(".")[-1] if "." in table else table
            reasons_html = "".join([f'<span class="reason-tag">{r}</span>' for r in reasons[:3]])
            st.markdown(
                f'<div class="match-card"><strong>{short_name}</strong><br/>{reasons_html}</div>',
                unsafe_allow_html=True
            )
    else:
        st.info("No candidate tables identified")


def display_step_4_graph_traversal(result: RetrievalResult):
    """Display Step 4: Graph Traversal."""
    timing_html = format_timing(result.timings.graph_traversal_ms)
    st.markdown(f'<div class="step-header">Step 4: Graph Traversal (JOINS_WITH) {timing_html}</div>', unsafe_allow_html=True)
    
    st.markdown(f"**Candidate tables:** {len(result.candidate_tables_before_filter)}")
    st.markdown(f"**Connecting tables found:** {len(result.connecting_tables)}")
    
    if result.connecting_tables:
        connecting_html = "".join([
            f'<span class="table-tag connecting-table">{t.split(".")[-1]}</span>'
            for t in result.connecting_tables
        ])
        st.markdown(f"Bridges: {connecting_html}", unsafe_allow_html=True)
    
    if result.joins:
        st.markdown("**Join Relationships:**")
        for t1, t2, cols in result.joins[:10]:
            t1_short = t1.split(".")[-1]
            t2_short = t2.split(".")[-1]
            cols_str = ", ".join(cols[:2]) if cols else "?"
            st.markdown(f"- `{t1_short}` ↔ `{t2_short}` on ({cols_str})")


def display_step_5_llm_filter(result: RetrievalResult):
    """Display Step 5: LLM Table Filtering."""
    timing_html = format_timing(result.timings.llm_filter_ms)
    st.markdown(f'<div class="step-header">Step 5: LLM Table Selection {timing_html}</div>', unsafe_allow_html=True)
    
    before_count = len(result.candidate_tables_before_filter)
    after_count = len(result.llm_filtered_tables) if result.llm_filtered_tables else len(result.selected_tables)
    
    st.markdown(f"**Before filtering:** {before_count} tables")
    st.markdown(f"**After LLM selection:** {after_count} tables")
    
    if result.llm_filtered_tables:
        selected_html = "".join([
            f'<span class="table-tag selected-table">{t.split(".")[-1]}</span>'
            for t in result.llm_filtered_tables
        ])
        st.markdown(f"Selected: {selected_html}", unsafe_allow_html=True)
        
        # Show filtered out tables
        filtered_out = [t for t in result.candidate_tables_before_filter 
                       if t not in result.llm_filtered_tables]
        if filtered_out:
            filtered_html = "".join([
                f'<span class="table-tag filtered-out">{t.split(".")[-1]}</span>'
                for t in filtered_out
            ])
            st.markdown(f"Filtered out: {filtered_html}", unsafe_allow_html=True)


def display_step_6_columns(result: RetrievalResult):
    """Display Step 6: Column Selection."""
    timing_html = format_timing(result.timings.column_selection_ms)
    st.markdown(f'<div class="step-header">Step 6: Column Selection {timing_html}</div>', unsafe_allow_html=True)
    
    for table_name in result.selected_tables:
        columns = result.table_columns.get(table_name, [])
        short_name = table_name.split(".")[-1] if "." in table_name else table_name
        
        total_note = ""
        if len(columns) == 10:
            total_note = " (top 10 by relevance)"
        elif len(columns) < 10:
            total_note = " (all columns)"
        
        with st.expander(f"**{short_name}** - {len(columns)} columns{total_note}"):
            for col in columns:
                col_name = col.get("name", col) if isinstance(col, dict) else col
                col_type = col.get("dataType", "") if isinstance(col, dict) else ""
                col_desc = col.get("description", "") if isinstance(col, dict) else ""
                
                if col_type:
                    st.markdown(f"- `{col_name}` *({col_type})*")
                else:
                    st.markdown(f"- `{col_name}`")
                if col_desc:
                    st.caption(col_desc)


def display_final_graph(result: RetrievalResult):
    """Display the final schema graph."""
    st.markdown('<div class="step-header">Final Schema Graph</div>', unsafe_allow_html=True)
    
    render_schema_graph(
        tables=result.selected_tables,
        connecting_tables=result.connecting_tables,
        joins=result.joins,
        table_reasons=result.table_reasons
    )


def main():
    st.markdown('<div class="main-header">Schema Explorer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Visualize how the retrieval algorithm finds relevant tables</div>',
        unsafe_allow_html=True
    )

    # Initialize retriever (cached)
    @st.cache_resource
    def get_retriever():
        return SchemaRetriever(
            falkordb_host=os.getenv("FALKORDB_HOST", "localhost"),
            falkordb_port=int(os.getenv("FALKORDB_PORT", "6379")),
            graph_name=os.getenv("GRAPH_NAME", "snowflake_context"),
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY", ""),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        )

    try:
        retriever = get_retriever()
    except ValueError as e:
        st.error(f"Configuration error: {e}")
        st.info("""
        Make sure the following environment variables are set:
        - **OPENROUTER_API_KEY**: Required for LLM calls (GPT-OSS-20B)
        - **OPENAI_API_KEY**: Optional, for embeddings (falls back to OpenRouter if not set)
        
        Set them in `../.env` or `falkordb-poc/streamlit/.env`
        """)
        return
    except Exception as e:
        st.error(f"Failed to connect to FalkorDB: {e}")
        st.info("Make sure FalkorDB is running on localhost:6379")
        return

    # Query input
    col1, col2 = st.columns([4, 1])
    with col1:
        query = st.text_input(
            "What do you want to know?",
            placeholder="e.g., Show me tables related to customer orders and their products",
            label_visibility="collapsed"
        )
    with col2:
        search_button = st.button("Search", type="primary", use_container_width=True)

    if search_button and query:
        with st.spinner("Running retrieval algorithm..."):
            try:
                result = retriever.retrieve(query)
            except Exception as e:
                st.error(f"Error during retrieval: {e}")
                import traceback
                st.code(traceback.format_exc())
                return

        # Create tabs for different views
        tab_steps, tab_graph = st.tabs(["Algorithm Steps", "Schema Graph"])
        
        with tab_steps:
            # Display all algorithm steps
            col_left, col_right = st.columns(2)
            
            with col_left:
                display_step_1_ner(result)
                display_step_2_lookups(result)
                display_step_3_union(result)
            
            with col_right:
                display_step_4_graph_traversal(result)
                display_step_5_llm_filter(result)
                display_step_6_columns(result)
        
        with tab_graph:
            if result.selected_tables:
                display_final_graph(result)
                
                # Summary below graph
                st.markdown("---")
                st.markdown("### Summary")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Selected Tables", len(result.selected_tables))
                with col2:
                    st.metric("Connecting Tables", len(result.connecting_tables))
                with col3:
                    st.metric("Join Relationships", len(result.joins))
                with col4:
                    total_time = result.timings.total_ms
                    if total_time >= 1000:
                        st.metric("Total Time", f"{total_time/1000:.2f}s")
                    else:
                        st.metric("Total Time", f"{total_time:.0f}ms")
            else:
                st.warning("No relevant tables found for your query.")

    elif search_button:
        st.warning("Please enter a query to search.")


if __name__ == "__main__":
    main()
