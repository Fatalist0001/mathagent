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

def clean_generated_code(raw: str) -> str:
    """
    Normalize raw model output to a single executable line.
    Removes markdown fences, comments, and import lines.
    Returns an empty string if nothing executable is left.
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
        lines.append(stripped)

    if not lines:
        return ""

    line = lines[0]
    line = re.sub(r"[.;]+$", "", line).strip()
    return line

def build_prompt(nl_task: str, previous_code: str = "", previous_error: str = "") -> str:
    """
    Build the single-line generation prompt for the model.
    Includes strict runtime constraints and optional retry context.
    """
    retry_hint = ""
    if previous_code or previous_error:
        retry_hint = f"""
Previous generated code (invalid): {previous_code}
Execution/parsing error: {previous_error}
Fix it.
"""

    return f"""
You are a math code generator.
Return ONLY Python code, exactly 1 line, and no explanations.
Use only these pre-defined names: x, y, z, t, symbols, integrate, diff, solve, simplify, sin, cos, tan, exp, log, sqrt, pi, np, spint, math, cmath.
Do not write import statements, def, class, loops, if statements, lambda, or function literals.
Do not use aliases like sp or sympy (they are not defined in runtime).
Do not use 'dx', 'dy', 'dz', or textual differential notation.
Your only output line MUST be exactly in this form: RESULT = <expr>
Do not add trailing punctuation.

Example:
Task: "Интеграл от 0 до 1 по функции (x-y) по dx"
Output: RESULT = integrate(x - y, (x, 0, 1))

Task: "{nl_task}"
{retry_hint}
"""

def run_model_task(nl_task: str):
    """
    Generate and execute model-produced code for one math task.
    Retries up to three times and prints generated code and final result.
    """
    x, y, z, t = symbols("x y z t")
    safe_locals = {
        "x": x, "y": y, "z": z, "t": t,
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
    safe_globals = {
        "__builtins__": {"print": print, "abs": abs, "min": min, "max": max}
    }

    previous_code = ""
    previous_error = ""

    for attempt in range(1, 4):
        prompt = build_prompt(nl_task, previous_code, previous_error)
        try:
            response = client.generate(
                model=model_name,
                prompt=prompt,
                think=False
            )
        except Exception as e:
            print("Error calling Ollama:", e)
            return

        line = clean_generated_code(response.response)
        if not line:
            previous_code = ""
            previous_error = "empty model output"
            continue

        if not line.startswith("RESULT"):
            line = f"RESULT = {line}"

        code = line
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
