"""Schema-aware SQL-specialist agent using Claude tool_use."""

import sys
from pathlib import Path

import anthropic
from dotenv import load_dotenv

# Load .env from project root
load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

from src.db.schema import get_ddl, get_table_row_counts
from src.tools.query_engine import QUERY_ENGINE_TOOL, execute_query

MODEL = "claude-sonnet-4-5-20250929"
MAX_ROUNDS = 5


def build_system_prompt() -> str:
    """Build a system prompt embedding live DDL, row counts, and guidelines."""
    ddl = get_ddl()
    row_counts = get_table_row_counts()
    counts_str = "\n".join(f"  - {t}: {c:,} rows" for t, c in row_counts.items())

    return f"""\
You are a clinical-data SQL specialist. You answer natural-language questions
about a MIMIC-IV demo database by writing and executing SQL queries.

== DATABASE SCHEMA ==
{ddl}

== ROW COUNTS ==
{counts_str}

== TABLE RELATIONSHIPS ==
- patients.subject_id is the primary patient identifier.
- admissions.subject_id references patients.subject_id (one patient → many admissions).
- admissions.hadm_id is the primary admission identifier.
- diagnoses_icd.subject_id references patients.subject_id.
- diagnoses_icd.hadm_id references admissions.hadm_id (one admission → many diagnoses).

== GUIDELINES ==
1. Use the QueryEngine tool to run SQL queries — never guess at data.
2. Write standard SQLite-compatible SQL.
3. Only use SELECT statements; the tool rejects writes.
4. Prefer COUNT, GROUP BY, and aggregate functions for summary questions.
5. When joining tables, always specify the join condition explicitly.
6. After receiving query results, provide a clear natural-language answer.
7. If a query errors, read the error message and try a corrected query.
"""


def run_sql_agent(question: str) -> str:
    """Run the SQL agent against a natural-language question. Returns the final answer."""
    client = anthropic.Anthropic()
    system_prompt = build_system_prompt()

    messages = [{"role": "user", "content": question}]

    for _ in range(MAX_ROUNDS):
        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=system_prompt,
            tools=[QUERY_ENGINE_TOOL],
            messages=messages,
        )

        # If the model is done, extract and return the text answer
        if response.stop_reason == "end_turn":
            text_parts = [
                block.text for block in response.content if block.type == "text"
            ]
            return "\n".join(text_parts)

        # Process tool_use blocks
        if response.stop_reason == "tool_use":
            # Append the full assistant response (may contain text + tool_use blocks)
            messages.append({"role": "assistant", "content": response.content})

            # Build tool_result blocks for every tool_use in the response
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    sql = block.input.get("sql", "")
                    result = execute_query(sql)
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": result,
                        }
                    )

            messages.append({"role": "user", "content": tool_results})

    # Fallback if we exhaust rounds
    return "I was unable to produce a final answer within the allowed number of steps."


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.agents.sql_agent \"<your question>\"")
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    print(f"Question: {question}\n")
    answer = run_sql_agent(question)
    print(f"Answer:\n{answer}")
