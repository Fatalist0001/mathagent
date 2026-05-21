from ollama import Client
from sympy import symbols, integrate, diff, solve, simplify, sin, cos, tan, exp, log, sqrt, pi
import numpy as np
import scipy.integrate as spint
import re
import ast
import math
import cmath

client = Client()
model_name = "qwen2.5-coder:1.5b"
MAX_LINES = 10

def clean_generated_code(raw: str, max_lines: int = MAX_LINES) -> str:
    """
    Normalize raw model output to an executable block.
    Keeps up to max_lines lines and removes markdown fences and imports.
    """
    text = raw.strip()

    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)

    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("import ") or stripped.startswith("from "):
            continue

        normalized = re.sub(r"[;]+$", "", line).rstrip()
        lines.append(normalized)
        if len(lines) >= max_lines:
            break

    return "\n".join(lines).strip()


def build_prompt(nl_task: str, previous_code: str = "", previous_error: str = "") -> str:
    """
    Build the multiline generation prompt for the model.
    Includes execution context, constraints, and retry feedback.
    """
    retry_hint = ""
    if previous_code or previous_error:
        retry_hint = f"""
Previous generated code (invalid):
{previous_code}
Execution/parsing error: {previous_error}
Fix it and return corrected code.
"""

    return f"""
You are a math code generator.
Return ONLY Python code (no explanations), with at most {MAX_LINES} lines.

Execution context:
- Your code is executed as-is with preloaded names:
  x, y, z, t, symbols, integrate, diff, solve, simplify, sin, cos, tan, exp, log, sqrt, pi, np, spint, math, cmath
- Do not write imports.
- Do not use aliases like sp or sympy (they are not defined in runtime).
- Do not define functions/classes.
- Avoid loops and if statements unless absolutely necessary.
- Do not use textual differential tokens like dx/dy/dz.
- The final line MUST assign: RESULT = <expr>
- You may use intermediate variables in previous lines.

Example:
Task: "Интеграл от 0 до 1 по функции (x-y) по dx"
Output:
expr = x - y
RESULT = integrate(expr, (x, 0, 1))

Task: "{nl_task}"
{retry_hint}
"""


def run_model_task(nl_task: str):
    """
    Generate up to MAX_LINES of code and execute it for a math task.
    Retries up to three attempts and prints generated code and result.
    """
    x, y, z, t = symbols("x y z t")
    safe_locals = {
        "x": x,
        "y": y,
        "z": z,
        "t": t,
        "symbols": symbols,
        "integrate": integrate,
        "diff": diff,
        "solve": solve,
        "simplify": simplify,
        "sin": sin,
        "cos": cos,
        "tan": tan,
        "exp": exp,
        "log": log,
        "sqrt": sqrt,
        "pi": pi,
        "np": np,
        "spint": spint,
        "math": math,
        "cmath": cmath,
    }
    safe_globals = {"__builtins__": {"print": print, "abs": abs, "min": min, "max": max}}

    previous_code = ""
    previous_error = ""

    for attempt in range(1, 4):
        prompt = build_prompt(nl_task, previous_code, previous_error)
        try:
            response = client.generate(
                model=model_name,
                prompt=prompt,
                think=False,
            )
        except Exception as e:
            print("Error calling Ollama:", e)
            return

        code = clean_generated_code(response.response)
        if not code:
            previous_code = ""
            previous_error = "empty model output"
            continue

        lines = code.splitlines()
        if not lines[-1].lstrip().startswith("RESULT"):
            lines[-1] = f"RESULT = {lines[-1].strip()}"
            code = "\n".join(lines)

        print(f"=== Generated Code (attempt {attempt}) ===")
        print(code)

        try:
            ast.parse(code, mode="exec")
            exec(code, safe_globals, safe_locals)
            result = safe_locals.get("RESULT")
            print("=== Result ===")
            print(result if result is not None else "Код выполнен, но RESULT не найден.")
            return
        except Exception as e:
            previous_code = code
            previous_error = str(e)

    print("Error executing model code after retries:", previous_error)


if __name__ == "__main__":
    task = input("Enter a math task: ")
    run_model_task(task)
