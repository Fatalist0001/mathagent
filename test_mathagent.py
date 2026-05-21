#!/usr/bin/env python3
import argparse
import json
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional


@dataclass
class TestCase:
    name: str
    task: str
    area: str
    difficulty: str
    expected_regex: Optional[str] = None


TEST_CASES = [
    TestCase(
        name="derivative_basic",
        area="sympy",
        difficulty="easy",
        task="Производная по x от x**3 + 2*x",
        expected_regex=r"3\*x\*\*2 \+ 2|3\*x\*\*2\+2",
    ),
    TestCase(
        name="simplify_fraction",
        area="sympy",
        difficulty="easy",
        task="Упрости выражение (x**2 - 1)/(x - 1)",
        expected_regex=r"x \+ 1|x\+1",
    ),
    TestCase(
        name="solve_linear",
        area="sympy",
        difficulty="easy",
        task="Реши уравнение 2*x - 4 = 0",
        expected_regex=r"2",
    ),
    TestCase(
        name="solve_quadratic",
        area="sympy",
        difficulty="medium",
        task="Реши уравнение x**2 - 4 = 0",
        expected_regex=r"-2|2",
    ),
    TestCase(
        name="approx_quad_value",
        area="sympy/numpy",
        difficulty="hard",
        task="Сделай полиномиальную аппроксимацию степени 2 для точек (0,1), (1,3), (2,7), (3,13), затем вычисли значение аппроксимации в точке x=2.5",
        expected_regex=r"(9\.75|39/4)",
    ),
    TestCase(
        name="definite_integral",
        area="sympy",
        difficulty="medium",
        task="Интеграл от 0 до 2 по функции x**2 + 3*x по dx",
        expected_regex=r"26/3",
    ),
    TestCase(
        name="indefinite_integral",
        area="sympy",
        difficulty="medium",
        task="Найди неопределенный интеграл x**2 по x",
        expected_regex=r"x\*\*3/3|x\*\*3 \/ 3",
    ),
    TestCase(
        name="trig_identity",
        area="sympy",
        difficulty="easy",
        task="Упрости sin(x)**2 + cos(x)**2",
        expected_regex=r"^1$|[^0-9]1[^0-9]",
    ),
    TestCase(
        name="nonlinear_system",
        area="sympy",
        difficulty="medium",
        task="Реши систему уравнений: x + y = 5, x*y = 6",
        expected_regex=r"\(2,\s*3\)|\(3,\s*2\)",
    ),
    TestCase(
        name="special_integral",
        area="sympy/scipy",
        difficulty="hard",
        task="Вычисли интеграл от 0 до pi функции sin(x)/x",
        expected_regex=r"(Si\(pi\)|1\.85)",
    ),
    TestCase(
        name="scipy_quad",
        area="scipy",
        difficulty="hard",
        task="Численно вычисли интеграл exp(-x**2) на [0,1] с помощью spint.quad",
        expected_regex=r"(0\.7468|0\.746)",
    ),
    TestCase(
        name="scipy_quad_sin",
        area="scipy",
        difficulty="medium",
        task="Численно вычисли интеграл sin(x) на [0, pi] с помощью spint.quad",
        expected_regex=r"(2\.0|2,)",
    ),
    TestCase(
        name="scipy_ode",
        area="scipy",
        difficulty="very-hard",
        task="Реши ОДУ y'=-2*y, y(0)=1 на [0,1] через spint.solve_ivp и верни y(1)",
        expected_regex=r"(0\.135|0\.13|exp\(-2\))",
    ),
]


def extract_generated_code_blocks(output: str) -> list[str]:
    pattern = re.compile(
        r"=== Generated Code(?: \(attempt \d+\))? ===\n(.*?)(?=\n=== Generated Code|\n=== Result ===|\nError executing model code|$)",
        re.DOTALL,
    )
    return [m.group(1).strip() for m in pattern.finditer(output)]


def run_case(case: TestCase, multiline: bool, timeout: int) -> dict:
    cmd = ["./run.sh"]
    if multiline:
        cmd.append("--multiline")

    try:
        proc = subprocess.run(
            cmd,
            input=case.task + "\n",
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        output = ((proc.stdout or "") + (proc.stderr or "")).strip()
        return_code = proc.returncode
    except subprocess.TimeoutExpired as e:
        output = ((e.stdout or "") + (e.stderr or "")).strip()
        return_code = -1

    if return_code == -1:
        status = "TIMEOUT"
    elif "Error calling Ollama" in output:
        status = "INFRA_ERROR"
    elif "Error executing model code" in output:
        status = "EXEC_ERROR"
    else:
        status = "PASS"

    result_match = re.search(r"=== Result ===\n(.+)", output, re.DOTALL)
    result_text = result_match.group(1).strip().splitlines()[0] if result_match else ""

    if status == "PASS" and case.expected_regex:
        if not re.search(case.expected_regex, result_text):
            status = "WRONG_ANSWER"

    return {
        "name": case.name,
        "task": case.task,
        "expected_regex": case.expected_regex,
        "status": status,
        "area": case.area,
        "difficulty": case.difficulty,
        "result": result_text,
        "generated_code_blocks": extract_generated_code_blocks(output),
        "output": output,
        "return_code": return_code,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="MathAgent quality smoke tests")
    parser.add_argument("--multiline", action="store_true", help="Use ./run.sh --multiline")
    parser.add_argument("--timeout", type=int, default=90, help="Per-test timeout in seconds")
    parser.add_argument("--only", type=str, default="", help="Run only tests whose name contains this substring")
    parser.add_argument("--save-dir", type=str, default="test_results", help="Directory to save json/jsonl reports")
    args = parser.parse_args()

    selected = [c for c in TEST_CASES if args.only.lower() in c.name.lower()]
    if not selected:
        print("No tests selected.")
        return 1

    print(f"Running {len(selected)} tests | multiline={args.multiline}")
    print("-" * 72)

    passed = 0
    all_results = []
    for case in selected:
        res = run_case(case, multiline=args.multiline, timeout=args.timeout)
        all_results.append(res)
        ok = res["status"] == "PASS"
        if ok:
            passed += 1
        print(f"[{res['status']}] {case.name} | {case.area} | {case.difficulty}")
        if res["result"]:
            print(f"result: {res['result']}")
        else:
            print("result: <none>")
        print("-" * 72)

    total = len(selected)
    print(f"Summary: {passed}/{total} PASS")

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode = "multiline" if args.multiline else "singleline"
    base = save_dir / f"report_{mode}_{ts}"

    summary = {
        "timestamp": ts,
        "mode": mode,
        "passed": passed,
        "total": total,
        "results": all_results,
    }

    json_path = base.with_suffix(".json")
    jsonl_path = base.with_suffix(".jsonl")
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with jsonl_path.open("w", encoding="utf-8") as f:
        for item in all_results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Saved report: {json_path}")
    print(f"Saved report: {jsonl_path}")
    return 0 if passed == total else 2


if __name__ == "__main__":
    raise SystemExit(main())
