"""
Snowflake Connection Test Script

Connects to Snowflake using key-pair authentication and verifies
access to SNOWFLAKE_SAMPLE_DATA.TPCH_SF1 schema.
Optionally runs TPC-H benchmark queries from data/tpch.sql.
"""

import re
import time
from pathlib import Path
from typing import Optional, List, Tuple

import snowflake.connector
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.backends import default_backend


# Connection parameters
ACCOUNT = "TNUUSNU-TD92668"
USER = "tomermes"
WAREHOUSE = "NEW_COMPUTE_WH"
ROLE = "ACCOUNTADMIN"
DATABASE = "SNOWFLAKE_SAMPLE_DATA"
SCHEMA = "TPCH_SF1"

# Private key (PEM format)
PRIVATE_KEY_PEM = """-----BEGIN PRIVATE KEY-----
MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQCd8JGjoJA+CNyn
cUfVZoSA1ijV10kyZeF/APQYW3bnw1AtF7TQsDen58DO6AJBog0lEqlZbjOJz6AT
bPejjfLL9PoYeKZNiIAMMid+9AWI5SjiNUsSLeAJUshTIiMQusG9Vj0L3E8pshZ5
6SpfmmHOfvXrJAlpmEC7sWzBzf/0Pk7T5jb+84oHVlrKtf0UucvyAI6dpjgoZ4Mz
JSg03SkAKSawBRtM32Pp5O5GJ3oxlV+/NF4sYTXyEE43svPJ9kb0rs1Fys2RfoND
GbZ2yy+CF0QG6pOL38BwQaUMg5WkrfyywUiuDRMY6gcq0+yPnIEfWpTUyhyt0UAX
hxGsHUqrAgMBAAECggEABQDa6zJY9Mar5K0/e9kr9Wp+D+CzAIUNuSm6+EF/pRPt
sRd4oXRX6sDYEvGl0sjagGqOQpVHRX32MbQlV+m7rIXcv3Qcmi/q0KtK4Htd+YTl
vf9zATxLEuKrzjVUo5Q8VRsJWJOCPfXnx5MJo/CfrrYLdamB7PXFIM8tJ3+l8D7u
/Rm7juu7Ziyp6XMT+0hch/8FxAC31Gv1FK4c/5J37GTyjmZjY8M+ogyVvra9E72e
AODwFnorPWiIjHgInlKqpTPesYJ5+kgp6HHc1dqSrWLA2EGbHmBJSlWTxeGiJVQr
/wnl94Z6lTdYLCtvWur5Y8sk1yE359csMPIJ3fcrEQKBgQDNYpdfrATkCev9dFCs
tksxJuZ8gsEfMho2BAMWwffrKIu0mk0mCJ20VmGUYcBk9EA5L938McdrvBOLAXuJ
2CtQMgR9NtQaZeDszTHkOYtzHgi4zxSASSSCj/zHTXR1lYz299eJM+TVsRZRDX7S
YYAFaBv53GaQP2KZIhMPhogE5wKBgQDE3Lm9g3RSdzOKTjvv0Rjr7xzpVkCcfwAw
jDz42/f/OlVZu/d+sXoYRrc/T8im8d2oTI3Iwb/m1lA0ewPm90HTpHtvs4o8vGBB
qn7BKMmPP9vLo+l0LnetnREpvJ3pD52tfa8ccFpSWxxbRfC5UQ6FG4ReJ6Hty3xg
WOy3IHlPnQKBgH+JUWZfc0oHvztMFyyopliHR2jZ6QJuIkiYhTKEkGa+bsJfbrjH
cOajHUT+znHiGl9okfghESydRaVz7jrSuVK7PH5kpaEe0mU5plmKQkXhyJi6PojK
4pkQwG8iccbybu6NSJIyX08zACCkuLP7R3wUAgtOCYJZWeiteBiT+bLRAoGBAKBi
N4z3mQBKjxoBzQD/uK8XOtW7aJ5XNb9XsaEKDQzJ6JlX8zYrv44hps+U36Nrb6va
2rSRbRfSyLtI8Y/tJ5sW6V3Cxz/eNQmqruQNp9DmNNq+qsb1yJkQWthHC9vB1jNv
LwgbXOq1we92lr1UFWFKXtgar+k9HBKewBQeB9ddAoGAbf+RsbRsVyN3QuJ/cgKP
1JX/SM4oB9i8vtUD7t7luTRNOEeAWoRIHcpDA/hgXvA/DUL/cSdMm7IJ+QmF8Px8
0HXe/0+AaC+NFnXIWn9hjWNoY+ab+jibDhlr4VACFy3kve4DcMPIT5XmTLWc526Z
0Gntoso6X0PaC74nXSsN8Ms=
-----END PRIVATE KEY-----"""


def load_private_key(pem_key: str, passphrase: Optional[str] = None) -> bytes:
    """Load a PEM private key and return it in DER format for Snowflake."""
    p_key = serialization.load_pem_private_key(
        pem_key.encode("utf-8"),
        password=passphrase.encode("utf-8") if passphrase else None,
        backend=default_backend(),
    )
    # Snowflake requires the key in DER format
    return p_key.private_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


def connect_and_verify_schema():
    """Connect to Snowflake and verify access to TPCH_SF1 schema."""
    print(f"Connecting to Snowflake account: {ACCOUNT}")
    print(f"User: {USER}, Warehouse: {WAREHOUSE}, Role: {ROLE}")
    print(f"Target: {DATABASE}.{SCHEMA}")
    print("-" * 60)

    # Load the private key
    private_key_der = load_private_key(PRIVATE_KEY_PEM)

    # Connect to Snowflake
    conn = snowflake.connector.connect(
        account=ACCOUNT,
        user=USER,
        private_key=private_key_der,
        warehouse=WAREHOUSE,
        role=ROLE,
    )

    try:
        cursor = conn.cursor()

        # Verify we can access the database
        print("\n1. Checking database access...")
        cursor.execute(f"USE DATABASE {DATABASE}")
        print(f"   ✓ Successfully connected to database: {DATABASE}")

        # Verify we can access the schema
        print("\n2. Checking schema access...")
        cursor.execute(f"USE SCHEMA {SCHEMA}")
        print(f"   ✓ Successfully connected to schema: {SCHEMA}")

        # List tables in the schema
        print(f"\n3. Listing tables in {DATABASE}.{SCHEMA}...")
        cursor.execute(f"""
            SELECT TABLE_NAME, ROW_COUNT, BYTES
            FROM {DATABASE}.INFORMATION_SCHEMA.TABLES
            WHERE TABLE_SCHEMA = '{SCHEMA}'
            ORDER BY TABLE_NAME
        """)
        
        tables = cursor.fetchall()
        if tables:
            print(f"   Found {len(tables)} tables:")
            print(f"   {'Table Name':<20} {'Row Count':>15} {'Size (MB)':>12}")
            print(f"   {'-'*20} {'-'*15} {'-'*12}")
            for table_name, row_count, size_bytes in tables:
                size_mb = (size_bytes or 0) / (1024 * 1024)
                row_str = f"{row_count:,}" if row_count else "N/A"
                print(f"   {table_name:<20} {row_str:>15} {size_mb:>11.2f}")
        else:
            print("   No tables found in schema.")

        # Run a quick sample query to verify read access
        print(f"\n4. Running sample query on NATION table...")
        cursor.execute(f"SELECT * FROM {DATABASE}.{SCHEMA}.NATION LIMIT 5")
        rows = cursor.fetchall()
        print(f"   ✓ Successfully queried NATION table, got {len(rows)} rows")
        
        # Show column names
        col_names = [desc[0] for desc in cursor.description]
        print(f"   Columns: {', '.join(col_names)}")

        print("\n" + "=" * 60)
        print("✓ All checks passed! Schema access verified successfully.")
        print("=" * 60)

    except snowflake.connector.errors.ProgrammingError as e:
        print(f"\n✗ Error accessing schema: {e}")
        raise
    finally:
        cursor.close()
        conn.close()
        print("\nConnection closed.")


def parse_sql_file(sql_file_path: str) -> List[Tuple[str, str]]:
    """
    Parse a SQL file and return a list of (query_name, query) tuples.
    
    Queries are separated by semicolons. Comments starting with '-- TPC-H'
    are used as query names.
    """
    with open(sql_file_path, 'r') as f:
        content = f.read()
    
    queries = []
    current_name = "Unknown"
    
    # Split by semicolons but preserve the structure
    # First, let's find all query blocks
    lines = content.split('\n')
    current_query_lines = []
    
    for line in lines:
        # Check if this is a TPC-H comment (query name)
        match = re.match(r'^--\s*(TPC-H\s+\d+.*?)$', line.strip())
        if match:
            # If we have accumulated query lines, save the previous query
            if current_query_lines:
                query_text = '\n'.join(current_query_lines).strip()
                if query_text:
                    queries.append((current_name, query_text))
                current_query_lines = []
            current_name = match.group(1).strip()
        else:
            current_query_lines.append(line)
    
    # Don't forget the last query
    if current_query_lines:
        query_text = '\n'.join(current_query_lines).strip()
        if query_text:
            queries.append((current_name, query_text))
    
    # Now split each query block by semicolons (in case there are multiple statements)
    final_queries = []
    for name, query_block in queries:
        # Split by semicolon but handle the case where there might be multiple statements
        statements = query_block.split(';')
        for i, stmt in enumerate(statements):
            stmt = stmt.strip()
            if stmt:
                # If there are multiple statements in a block, append an index
                if len([s for s in statements if s.strip()]) > 1:
                    final_queries.append((f"{name} (part {i+1})", stmt))
                else:
                    final_queries.append((name, stmt))
    
    return final_queries


def run_tpch_queries(sql_file_path: str):
    """
    Connect to Snowflake and run all TPC-H queries from the SQL file.
    Logs success/failure for each query and summary at the end.
    """
    print(f"\n{'='*60}")
    print("Running TPC-H Benchmark Queries")
    print(f"{'='*60}")
    print(f"SQL File: {sql_file_path}")
    print(f"Target: {DATABASE}.{SCHEMA}")
    print("-" * 60)
    
    # Parse the SQL file
    queries = parse_sql_file(sql_file_path)
    print(f"Found {len(queries)} queries to execute\n")
    
    # Load the private key
    private_key_der = load_private_key(PRIVATE_KEY_PEM)
    
    # Connect to Snowflake
    conn = snowflake.connector.connect(
        account=ACCOUNT,
        user=USER,
        private_key=private_key_der,
        warehouse=WAREHOUSE,
        role=ROLE,
    )
    
    success_count = 0
    failure_count = 0
    skipped_count = 0
    results = []
    
    try:
        cursor = conn.cursor()
        
        # Set the database and schema
        cursor.execute(f"USE DATABASE {DATABASE}")
        cursor.execute(f"USE SCHEMA {SCHEMA}")
        
        for i, (query_name, query) in enumerate(queries, 1):
            print(f"\n[{i}/{len(queries)}] {query_name}")
            print("-" * 40)
            
            # Skip queries that reference external schemas we don't have access to
            if 'ben_accountdata' in query.lower():
                print(f"   ⏭ SKIPPED: Query references external schema 'ben_accountdata'")
                skipped_count += 1
                results.append((query_name, 'SKIPPED', 0, 'External schema reference'))
                continue
            
            start_time = time.time()
            try:
                cursor.execute(query)
                rows = cursor.fetchall()
                elapsed = time.time() - start_time
                row_count = len(rows)
                
                print(f"   ✓ SUCCESS: {row_count} rows returned in {elapsed:.2f}s")
                success_count += 1
                results.append((query_name, 'SUCCESS', elapsed, f'{row_count} rows'))
                
            except snowflake.connector.errors.ProgrammingError as e:
                elapsed = time.time() - start_time
                error_msg = str(e).split('\n')[0][:100]  # First line, truncated
                print(f"   ✗ FAILED: {error_msg}")
                failure_count += 1
                results.append((query_name, 'FAILED', elapsed, error_msg))
    
    finally:
        cursor.close()
        conn.close()
    
    # Print summary
    print("\n" + "=" * 60)
    print("TPC-H BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"\n{'Query Name':<30} {'Status':<10} {'Time (s)':<10} {'Result'}")
    print("-" * 80)
    
    for query_name, status, elapsed, result in results:
        status_icon = "✓" if status == 'SUCCESS' else ("⏭" if status == 'SKIPPED' else "✗")
        # Truncate query name if too long
        display_name = query_name[:28] + ".." if len(query_name) > 30 else query_name
        result_display = result[:30] + ".." if len(result) > 32 else result
        print(f"{display_name:<30} {status_icon} {status:<8} {elapsed:>8.2f}   {result_display}")
    
    print("-" * 80)
    total = success_count + failure_count + skipped_count
    print(f"\nTotal: {total} queries")
    print(f"  ✓ Success:  {success_count}")
    print(f"  ✗ Failed:   {failure_count}")
    print(f"  ⏭ Skipped:  {skipped_count}")
    
    print("\n" + "=" * 60)
    if failure_count == 0:
        print("✓ ALL TPC-H QUERIES COMPLETED SUCCESSFULLY!")
    else:
        print(f"⚠ {failure_count} queries failed. See details above.")
    print("=" * 60)
    
    return success_count, failure_count, skipped_count


if __name__ == "__main__":
    # First verify schema access
    connect_and_verify_schema()
    
    # Then run TPC-H queries
    # Get the path to the SQL file relative to this script
    script_dir = Path(__file__).parent.parent  # Go up to falkordb-poc directory
    sql_file = script_dir / "data" / "tpch.sql"
    
    if sql_file.exists():
        run_tpch_queries(str(sql_file))
    else:
        print(f"\n✗ SQL file not found: {sql_file}")
        print("  Make sure data/tpch.sql exists in the falkordb-poc directory.")
