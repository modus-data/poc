"""
Graph Visualization for Schema Explorer

Uses streamlit-agraph to render interactive schema graphs.
"""

import streamlit as st
from streamlit_agraph import agraph, Node, Edge, Config


def render_schema_graph(
    tables: list[str],
    connecting_tables: list[str],
    joins: list[tuple[str, str, list[str]]],  # (table1, table2, join_columns)
    table_reasons: dict[str, list[str]]
) -> None:
    """
    Render an interactive schema graph using streamlit-agraph.
    
    Args:
        tables: List of selected table full names
        connecting_tables: List of intermediate connecting table names
        joins: List of (table1, table2, join_columns) tuples for JOINS_WITH edges
        table_reasons: Dict mapping table names to their selection reasons
    """
    nodes = []
    edges = []
    
    # Track all tables to display
    all_tables = set(tables) | set(connecting_tables)
    
    # Create nodes for selected tables (highlighted)
    for table in tables:
        short_name = table.split(".")[-1] if "." in table else table
        reasons = table_reasons.get(table, [])
        tooltip = f"{table}\n\nReasons:\n" + "\n".join(f"• {r}" for r in reasons[:5])
        
        nodes.append(Node(
            id=table,
            label=short_name,
            size=30,
            color="#4CAF50",  # Green for selected tables
            title=tooltip,
            font={"color": "#ffffff", "size": 14},
            borderWidth=2,
            borderWidthSelected=4,
        ))
    
    # Create nodes for connecting tables (dimmed)
    for table in connecting_tables:
        if table not in tables:  # Don't duplicate
            short_name = table.split(".")[-1] if "." in table else table
            
            nodes.append(Node(
                id=table,
                label=short_name,
                size=25,
                color="#9E9E9E",  # Grey for connecting tables
                title=f"{table}\n(Connecting table)",
                font={"color": "#ffffff", "size": 12},
                borderWidth=1,
            ))
    
    # Create edges for joins
    seen_edges = set()
    for table1, table2, join_cols in joins:
        # Only create edge if both tables are in our display set
        if table1 in all_tables and table2 in all_tables:
            # Avoid duplicate edges
            edge_key = tuple(sorted([table1, table2]))
            if edge_key not in seen_edges:
                seen_edges.add(edge_key)
                
                # Format join columns for label
                join_label = ", ".join(join_cols[:2])  # Limit to 2 columns
                if len(join_cols) > 2:
                    join_label += f" (+{len(join_cols) - 2})"
                
                edges.append(Edge(
                    source=table1,
                    target=table2,
                    label=join_label if join_label else "JOINS",
                    color="#666666",
                    width=2,
                    font={"size": 10, "color": "#888888"},
                ))
    
    # Configure the graph layout
    config = Config(
        width="100%",
        height=500,
        directed=False,
        physics=True,
        hierarchical=False,
        nodeHighlightBehavior=True,
        highlightColor="#F7A7A6",
        collapsible=False,
        node={
            "labelProperty": "label",
            "renderLabel": True,
        },
        link={
            "labelProperty": "label",
            "renderLabel": True,
        },
    )
    
    # Render the graph
    if nodes:
        agraph(nodes=nodes, edges=edges, config=config)
    else:
        st.info("No tables to display in graph.")


def render_simple_table_graph(
    tables: list[dict],
    edges: list[tuple[str, str]]
) -> None:
    """
    Render a simple graph of tables with edges.
    
    Args:
        tables: List of table dicts with 'name', 'selected', 'reasons' keys
        edges: List of (table1, table2) edge tuples
    """
    nodes = []
    edge_list = []
    
    for table in tables:
        name = table.get("name", "")
        is_selected = table.get("selected", False)
        reasons = table.get("reasons", [])
        
        short_name = name.split(".")[-1] if "." in name else name
        tooltip = f"{name}"
        if reasons:
            tooltip += "\n\nReasons:\n" + "\n".join(f"• {r}" for r in reasons[:5])
        
        nodes.append(Node(
            id=name,
            label=short_name,
            size=30 if is_selected else 25,
            color="#4CAF50" if is_selected else "#9E9E9E",
            title=tooltip,
            font={"color": "#ffffff", "size": 14 if is_selected else 12},
        ))
    
    seen_edges = set()
    for t1, t2 in edges:
        edge_key = tuple(sorted([t1, t2]))
        if edge_key not in seen_edges:
            seen_edges.add(edge_key)
            edge_list.append(Edge(
                source=t1,
                target=t2,
                color="#666666",
                width=2,
            ))
    
    config = Config(
        width="100%",
        height=500,
        directed=False,
        physics=True,
        hierarchical=False,
    )
    
    if nodes:
        agraph(nodes=nodes, edges=edge_list, config=config)
    else:
        st.info("No tables to display.")
