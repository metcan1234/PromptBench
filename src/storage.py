import sqlite3
from datetime import datetime
from src.config import DB_PATH


def _get_conn():
    return sqlite3.connect(DB_PATH)


def init_db():
    conn = _get_conn()
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_name TEXT,
            prompt_template TEXT,
            avg_rouge REAL,
            avg_judge REAL,
            avg_latency_ms REAL,
            avg_tokens INTEGER,
            created_at TIMESTAMP
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS run_details (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER,
            input TEXT,
            expected TEXT,
            output TEXT,
            rouge_l REAL,
            judge_score INTEGER,
            latency_ms REAL,
            input_tokens INTEGER,
            output_tokens INTEGER,
            FOREIGN KEY (run_id) REFERENCES runs(id)
        )
    """)
    conn.commit()
    conn.close()


def save_run(task_name: str, prompt_template: str, results: list) -> int:
    import statistics

    avg_rouge = statistics.mean(r["rouge_l"] for r in results)
    avg_judge = statistics.mean(r["judge_score"] for r in results)
    avg_latency = statistics.mean(r["latency_ms"] for r in results)
    avg_tokens = statistics.mean(
        r["input_tokens"] + r["output_tokens"] for r in results
    )

    conn = _get_conn()
    c = conn.cursor()
    c.execute(
        """
        INSERT INTO runs (task_name, prompt_template, avg_rouge, avg_judge, avg_latency_ms, avg_tokens, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """,
        (
            task_name,
            prompt_template,
            avg_rouge,
            avg_judge,
            avg_latency,
            avg_tokens,
            datetime.utcnow(),
        ),
    )
    run_id = c.lastrowid

    for r in results:
        c.execute(
            """
            INSERT INTO run_details (run_id, input, expected, output, rouge_l, judge_score, latency_ms, input_tokens, output_tokens)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                run_id,
                r["input"],
                r["expected"],
                r["output"],
                r["rouge_l"],
                r["judge_score"],
                r["latency_ms"],
                r["input_tokens"],
                r["output_tokens"],
            ),
        )

    conn.commit()
    conn.close()
    return run_id


def get_all_runs() -> list:
    conn = _get_conn()
    c = conn.cursor()
    c.execute(
        "SELECT id, task_name, prompt_template, avg_rouge, avg_judge, avg_latency_ms, avg_tokens, created_at FROM runs ORDER BY created_at DESC"
    )
    rows = c.fetchall()
    conn.close()
    return [
        {
            "id": r[0],
            "task_name": r[1],
            "prompt_template": r[2],
            "avg_rouge": r[3],
            "avg_judge": r[4],
            "avg_latency_ms": r[5],
            "avg_tokens": r[6],
            "created_at": r[7],
        }
        for r in rows
    ]


def get_run_details(run_id: int) -> list:
    conn = _get_conn()
    c = conn.cursor()
    c.execute(
        "SELECT id, run_id, input, expected, output, rouge_l, judge_score, latency_ms, input_tokens, output_tokens FROM run_details WHERE run_id = ?",
        (run_id,),
    )
    rows = c.fetchall()
    conn.close()
    return [
        {
            "id": r[0],
            "run_id": r[1],
            "input": r[2],
            "expected": r[3],
            "output": r[4],
            "rouge_l": r[5],
            "judge_score": r[6],
            "latency_ms": r[7],
            "input_tokens": r[8],
            "output_tokens": r[9],
        }
        for r in rows
    ]