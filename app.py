"""
Streamlit SQL Unit Test Generator (professional template)
Features:
 - Paste SQL or upload .sql file
 - Upload CSVs (tables) or provide schema (JSON)
 - Parse SQL using sqlglot to identify tables/columns
 - Generate pytest-compatible test file(s)
 - Optionally run tests against an in-memory DuckDB instance
 - Export tests + sample data as a ZIP for CI
"""

import streamlit as st
from typing import Dict, List, Tuple
import sqlglot
import pandas as pd
import duckdb
import io
import json
import tempfile
import os
import zipfile
import textwrap
import uuid
from datetime import datetime

st.set_page_config(page_title="SQL Unit Test Generator", layout="wide", initial_sidebar_state="expanded")

# -------------------------
# Helpers
# -------------------------
def parse_tables_and_columns(sql: str) -> Dict[str, List[str]]:
    """
    Use sqlglot to parse SQL and extract referenced tables and projected columns.
    Returns mapping: {table_name: [col1, col2, ...]} - columns may be empty when not obvious
    """
    try:
        ast = sqlglot.parse_one(sql)
    except Exception:
        # fallback: return empty parse
        return {}
    tables = {}
    # collect table identifiers
    for node in ast.find_all(sqlglot.exp.Table):
        table_name = ".".join(part for part in node.name.split(".") if part)
        tables.setdefault(table_name, [])
    # attempt to collect projected columns (SELECT list)
    try:
        select = next(ast.find_all(sqlglot.exp.Select))
        for proj in select.expressions:
            # expression may have alias
            try:
                alias = getattr(proj, "alias_or_name", None)
                if alias:
                    col = alias
                else:
                    col = proj.sql(dialect="")  # best-effort representation
                # Heuristic: if column contains table.column, attach to that table
                if "." in col:
                    t, c = col.split(".", 1)
                    if t in tables:
                        tables[t].append(c)
                    else:
                        tables.setdefault(t, []).append(c)
                else:
                    # append as generic column under special 'PROJECTION' table
                    tables.setdefault("__projection__", []).append(col)
            except Exception:
                continue
    except StopIteration:
        pass
    return tables

def infer_schema_from_csvs(uploaded_files: Dict[str, io.BytesIO]) -> Dict[str, pd.DataFrame]:
    """
    Read uploaded CSV file-like objects into pandas DataFrames.
    Keys for uploaded_files expected to be filenames.
    """
    dfs = {}
    for fname, filelike in uploaded_files.items():
        try:
            df = pd.read_csv(filelike)
        except Exception:
            try:
                filelike.seek(0)
                df = pd.read_csv(filelike, sep="|")
            except Exception:
                filelike.seek(0)
                df = pd.read_csv(filelike, engine="python")
        dfs[fname] = df
    return dfs

def generate_test_code(sql: str, tables: Dict[str, List[str]], sample_dfs: Dict[str, pd.DataFrame], run_query_helper_name="run_query") -> str:
    """
    Generate a pytest file content that:
     - creates in-memory tables (using duckdb via pandas)
     - runs the SQL
     - performs basic tests: column presence, non-null for key fields, simple row count expectations if provided
    """
    now = datetime.utcnow().isoformat()
    header = f'"""\nAuto-generated tests\nGenerated: {now} UTC\nDo not edit unless required.\n"""'
    imports = textwrap.dedent("""
    import duckdb
    import pandas as pd
    import pytest
    """)
    setup_db = textwrap.dedent("""
    @pytest.fixture(scope="module")
    def duckdb_con():
        # create a duckdb in-memory connection
        con = duckdb.connect(database=':memory:')
        yield con
        con.close()
    """)
    load_tables_code = ""
    for fname, df in sample_dfs.items():
        var_name = os.path.splitext(os.path.basename(fname))[0]
        # encode df to csv string and load via pandas in test to ensure portability
        csv_str = df.to_csv(index=False)
        # escape triple quotes safely
        csv_literal = '"""' + csv_str.replace('"""', '\\"\\"\\"') + '"""'
        load_tables_code += textwrap.dedent(f"""
        def load_{var_name}(con):
            csv_str = {csv_literal}
            df = pd.read_csv(io.StringIO(csv_str))
            con.register('{var_name}_df', df)
            # create a persistent table from dataframe
            con.execute("CREATE TABLE {var_name} AS SELECT * FROM {var_name}_df")
        """)
    # Basic test functions
    test_functions = ""
    # test: parses and runs
    test_functions += textwrap.dedent(f"""
    def test_query_runs(duckdb_con):
        \"\"\"Basic smoke test: query executes without error and returns a dataframe\"\"\"
    """)
    # load sample tables
    for fname in sample_dfs.keys():
        var = os.path.splitext(os.path.basename(fname))[0]
        test_functions += f"    load_{var}(duckdb_con)\n"
    # run the SQL
    sql_escaped = sql.replace('"""', '\\"\\"\\"')
    test_functions += f'    df = duckdb_con.execute("""{sql_escaped}""").df()\n'
    test_functions += "    assert isinstance(df, pd.DataFrame)\n"
    # test for expected columns if projection found
    projection_cols = tables.get("__projection__", [])
    if projection_cols:
        # sanitize column names to simple list
        proj_list = [c.strip() for c in projection_cols if c.strip()]
        test_functions += f"    expected_cols = {proj_list}\n"
        test_functions += "    # check that all expected columns are in result (order may vary)\n"
        test_functions += "    for c in expected_cols:\n        test_functions += \"        assert c in df.columns, f'Expected column {c} not found in query result'\\n\"\n"
    # test for not null on first column of each input table (heuristic)
    for fname, df in sample_dfs.items():
        var = os.path.splitext(os.path.basename(fname))[0]
        if not df.empty:
            first_col = df.columns[0]
            test_functions += textwrap.dedent(f"""
            
    def test_source_table_{var}_not_null(duckdb_con):
        load_{var}(duckdb_con)
        res = duckdb_con.execute("SELECT COUNT(*) as cnt_nulls FROM {var} WHERE {first_col} IS NULL").fetchdf()
        assert res['cnt_nulls'].iloc[0] == 0, "Nulls found in key column {first_col} of table {var}"
            """)
    # combine all parts
    complete = "\n\n".join([header, imports, "import io", setup_db, load_tables_code, test_functions])
    # tidy: ensure consistent indentation for generated strings in tests
    return complete

def make_zip_package(test_code: str, sample_dfs: Dict[str, pd.DataFrame]) -> bytes:
    """
    Create a ZIP containing:
     - tests/test_sql.py (pytest file)
     - sample_data/*.csv
     - README.md
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        # tests file
        z.writestr("tests/test_sql.py", test_code)
        # sample CSVs
        for fname, df in sample_dfs.items():
            z.writestr(f"sample_data/{fname}", df.to_csv(index=False))
        # minimal README
        readme = textwrap.dedent("""
        SQL Unit Test Suite
        -------------------
        - tests/test_sql.py : pytest-compatible tests (use `pytest -q`)
        - sample_data/* : sample CSVs used by tests
        Tips:
        - Add this project to CI and run `pytest` as part of validation
        - Edit sample_data CSVs to reflect edge-case scenarios for better coverage
        """)
        z.writestr("README.md", readme)
    buf.seek(0)
    return buf.read()

# -------------------------
# App UI
# -------------------------
st.markdown("# 🧪 SQL Unit Test Generator — Professional")
st.sidebar.header("Configuration")

with st.sidebar.expander("Options & Appearance", expanded=True):
    show_preview = st.checkbox("Show generated pytest file preview", value=True)
    attempt_parse = st.checkbox("Attempt SQL parse (sqlglot)", value=True)
    run_tests = st.checkbox("Run generated tests now (uses duckdb)", value=False)
    project_name = st.text_input("Project name", value="sql_test_project")
    download_zip_name = st.text_input("Export ZIP name", value=f"{project_name}_tests.zip")

# Main input area
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("SQL input")
    sql_input = st.text_area("Paste SQL query or SELECT a .sql file", height=220)
    uploaded_sql_file = st.file_uploader("Or upload .sql file (optional)", type=["sql"], accept_multiple_files=False)
    if uploaded_sql_file and not sql_input.strip():
        try:
            sql_input = uploaded_sql_file.read().decode("utf-8")
        except:
            uploaded_sql_file.seek(0)
            sql_input = uploaded_sql_file.read().decode("latin-1")
    st.markdown("---")
    st.subheader("Sample data (optional)")
    uploaded_csvs = st.file_uploader("Upload CSVs representing tables referenced by your SQL (multiple)", type=["csv"], accept_multiple_files=True)

with col2:
    st.subheader("Quick start templates")
    if st.button("Insert simple SELECT example"):
        sample_sql = "SELECT id, name, amount FROM orders WHERE amount > 100"
        sql_input = sample_sql
        st.experimental_rerun()
    if st.button("Insert JOIN example"):
        sql_input = "SELECT a.id, a.name, b.total FROM customers a JOIN orders b ON a.id = b.customer_id WHERE b.total > 0"
        st.experimental_rerun()
    st.markdown("---")
    st.subheader("Guidance")
    st.markdown("""
    - Upload CSVs with filenames matching table names (or similar).
    - Use `project_name` to label the export.
    - Toggle `Run generated tests now` to execute tests in-memory (DuckDB).
    """)

# Process uploaded CSVs
uploaded_files_map = {}
if uploaded_csvs:
    for f in uploaded_csvs:
        uploaded_files_map[f.name] = io.BytesIO(f.read())

sample_dfs = infer_schema_from_csvs(uploaded_files_map) if uploaded_files_map else {}

# Parse SQL when requested
tables = {}
if sql_input.strip():
    if attempt_parse:
        try:
            tables = parse_tables_and_columns(sql_input)
            st.success("SQL parsed successfully" if tables else "Parsed SQL (no tables/projection identified).")
        except Exception as e:
            st.error(f"SQL parse failed: {e}")
    else:
        st.info("SQL parsing is disabled (enable 'Attempt SQL parse' in sidebar).")

# Show parsed result
with st.expander("Parsed tables & projected columns", expanded=False):
    if tables:
        st.json(tables)
    else:
        st.write("No parsed table/column information available. Upload sample CSVs to provide schema context.")

# Generate test code
if st.button("Generate unit tests"):
    if not sql_input.strip():
        st.warning("Please provide SQL input first.")
    else:
        # If no sample data provided, create small synthetic samples for referenced tables
        if not sample_dfs and tables:
            st.info("No CSVs uploaded. Creating tiny synthetic sample tables for referenced tables.")
            for t in tables.keys():
                if t == "__projection__":
                    continue
                # small DF with 3 rows and guessed columns
                cols = tables.get(t) or ["id", "name", "value"]
                df = pd.DataFrame({c: [f"{c}_1", f"{c}_2", f"{c}_3"] for c in cols})
                sample_dfs[f"{t}.csv"] = df

        test_code = generate_test_code(sql_input, tables, sample_dfs)

        if show_preview:
            st.subheader("Generated pytest tests")
            st.code(test_code, language="python")

        # create zip
        zip_bytes = make_zip_package(test_code, sample_dfs)
        st.download_button(label="Download test package (ZIP)", data=zip_bytes, file_name=download_zip_name, mime="application/zip")
        st.success("Test package ready. Download and integrate into your repo or CI pipeline.")

        # Optionally run tests now
        if run_tests:
            st.info("Running tests in an in-memory DuckDB. This runs generated tests programmatically.")
            try:
                # Create temp dir, write tests and sample data, then run them via pytest programmatic invocation
                tmpdir = tempfile.mkdtemp(prefix="sqltest_")
                os.makedirs(os.path.join(tmpdir, "tests"), exist_ok=True)
                with open(os.path.join(tmpdir, "tests", "test_sql.py"), "w", encoding="utf-8") as fh:
                    fh.write(test_code)
                for fname, df in sample_dfs.items():
                    df.to_csv(os.path.join(tmpdir, "sample_data_" + fname), index=False)

                # Run the tests using pytest (programmatic)
                import pytest
                # run pytest on the tmpdir/tests folder
                rescode = pytest.main(["-q", os.path.join(tmpdir, "tests")])
                if rescode == 0:
                    st.success("All generated tests passed (exit code 0).")
                else:
                    st.error(f"Some generated tests failed (pytest exit code {rescode}). Check the downloaded package for details.")
            except Exception as e:
                st.exception(f"Error running tests: {e}")

st.markdown("---")
st.caption("Built with ❤️ — Streamlit, sqlglot, pandas, duckdb. Customize test templates for your team's standards.")
