"""Tier-2: on-demand symbolic checking of a single step.

Two checkers, tried in order:
  1. ArithmeticChecker (no model, ~1 ms): finds purely numeric claims such as "4 \\times 5 = 20" or
     "6B = 30 => B = 5"-free arithmetic like "37 - 7 = 30", evaluates both sides exactly with SymPy.
     Any false claim -> UNSAT with the offending equation as the repair hint.
  2. LLMTranslator (optional, needs a code model): asks the model for a short SymPy/Z3 program that
     encodes the problem's givens and the step's claim, runs it in a subprocess with a timeout,
     and reads a VERDICT line.
Statuses: UNSAT (step contradicts), CONSISTENT, CERTIFIED (goal entailed), UNKNOWN.

Wording for the paper: results are sound *relative to the translation*. The subprocess is a timeout
and import allow-list, NOT a security sandbox; only run model-written code on machines you control.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Optional

import sympy as sp


@dataclass
class Tier2Result:
    status: str                       # UNSAT | CONSISTENT | CERTIFIED | UNKNOWN
    hint: str = ""
    ms: float = 0.0
    checker: str = ""
    n_claims: int = 0
    translator_tokens: int = 0
    detail: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- 1. arithmetic
_NUM_EXPR = r"[-+]?[\(\s]*\d[\d\s\.\+\-\*/\^\(\)×·÷]*"
_EQ_RE = re.compile(rf"({_NUM_EXPR})\s*=\s*({_NUM_EXPR})(?![\w\d])")


def _latex_to_plain(s: str) -> str:
    s = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = s.replace("\\times", "*").replace("\\cdot", "*").replace("\\div", "/")
    s = s.replace("×", "*").replace("·", "*").replace("÷", "/")
    s = s.replace("\\left", "").replace("\\right", "").replace("$", "").replace("\\(", "").replace("\\)", "")
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)            # 1,000 -> 1000
    return s


def _safe_eval(expr: str):
    expr = expr.strip().replace("^", "**")
    if not expr or not re.fullmatch(r"[\d\s\.\+\-\*/\(\)sqrt]+", expr):
        return None
    if not re.search(r"\d", expr):
        return None
    try:
        return sp.nsimplify(sp.sympify(expr, rational=True))
    except Exception:
        return None


class ArithmeticChecker:
    name = "arithmetic"

    def check(self, step: str) -> Tier2Result:
        t0 = time.perf_counter()
        text = _latex_to_plain(step)
        claims, bad = 0, None
        for m in _EQ_RE.finditer(text):
            lhs, rhs = m.group(1), m.group(2)
            if not re.search(r"[\+\-\*/\^]|sqrt", lhs + rhs):   # "x = 5" style or bare numbers: not arithmetic
                continue
            a, b = _safe_eval(lhs), _safe_eval(rhs)
            if a is None or b is None:
                continue
            claims += 1
            try:
                ok = bool(sp.simplify(a - b) == 0) or abs(float(a) - float(b)) < 1e-9 * max(1.0, abs(float(b)))
            except Exception:
                continue
            if not ok:
                bad = f"{lhs.strip()} = {rhs.strip()} is false: the left side equals {sp.nsimplify(a)}."
                break
        ms = (time.perf_counter() - t0) * 1000
        if bad:
            return Tier2Result("UNSAT", hint=bad, ms=ms, checker=self.name, n_claims=claims)
        if claims:
            return Tier2Result("CONSISTENT", ms=ms, checker=self.name, n_claims=claims)
        return Tier2Result("UNKNOWN", ms=ms, checker=self.name)


# ----------------------------------------------------------------------------- 2. LLM translator
TRANSLATOR_PROMPT = """You check one step of a maths solution with SymPy.
Write a short Python program that:
- declares the problem's unknowns with sympy.symbols,
- encodes the problem's given facts as equations,
- encodes ONLY the claim made in the NEW STEP,
- prints exactly one final line: "VERDICT: CONTRADICTION" if the claim is impossible given the facts,
  "VERDICT: CONSISTENT" if it follows from or agrees with them, or "VERDICT: UNKNOWN" if it cannot be encoded.
Use only `sympy`, `math` and `fractions`. No input, files or network. Output only a ```python block.

### Example
PROBLEM: A red rope is 4 times the blue rope; the yellow rope is 7 cm longer than the blue one; together they are 37 cm. How long is the red rope?
NEW STEP: 4B + B + (B - 7) = 37, so 6B = 44.
```python
import sympy as sp
R, B, Y = sp.symbols('R B Y')
facts = [sp.Eq(R, 4*B), sp.Eq(Y, B + 7), sp.Eq(R + B + Y, 37)]
sol = sp.solve(facts, [R, B, Y], dict=True)[0]
claim = sp.Eq(6*B, 44)
print("VERDICT: CONSISTENT" if sp.simplify(claim.lhs.subs(sol) - claim.rhs.subs(sol)) == 0 else "VERDICT: CONTRADICTION")
```

### Task
PROBLEM: {problem}
PREVIOUS STEPS (accepted): {previous}
NEW STEP: {step}
"""

_ALLOWED_IMPORT = re.compile(r"^\s*(import|from)\s+(sympy|math|fractions|z3)\b")


def _code_is_allowed(code: str) -> bool:
    for line in code.splitlines():
        if re.match(r"^\s*(import|from)\s", line) and not _ALLOWED_IMPORT.match(line):
            return False
    banned = ("open(", "exec(", "eval(", "__import__", "subprocess", "os.", "sys.", "socket", "input(")
    return not any(b in code for b in banned)


def run_sandboxed(code: str, timeout: float = 2.0) -> tuple[str, str]:
    if not _code_is_allowed(code):
        return "UNKNOWN", "blocked import/call"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        path = f.name
    try:
        r = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=timeout)
        out = (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return "UNKNOWN", "timeout"
    m = re.findall(r"VERDICT:\s*(CONTRADICTION|CONSISTENT|UNKNOWN)", out)
    if not m:
        return "UNKNOWN", out[-300:]
    return {"CONTRADICTION": "UNSAT", "CONSISTENT": "CONSISTENT", "UNKNOWN": "UNKNOWN"}[m[-1]], out[-300:]


class LLMTranslator:
    name = "llm_sympy"

    def __init__(self, model, tokenizer, max_new_tokens: int = 384, timeout: float = 2.0):
        self.model, self.tok = model, tokenizer
        self.max_new_tokens, self.timeout = max_new_tokens, timeout

    def check(self, problem: str, previous: list[str], step: str) -> Tier2Result:
        import torch
        t0 = time.perf_counter()
        prev = " | ".join(s.strip()[-300:] for s in previous[-4:]) or "(none)"
        prompt = TRANSLATOR_PROMPT.format(problem=problem.strip(), previous=prev, step=step.strip()[-800:])
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True)
        x = self.tok(text, return_tensors="pt").to(next(self.model.parameters()).device)
        with torch.no_grad():
            out = self.model.generate(**x, max_new_tokens=self.max_new_tokens, do_sample=False)
        new = out[0, x["input_ids"].shape[1]:]
        reply = self.tok.decode(new, skip_special_tokens=True)
        m = re.search(r"```python\s*(.*?)```", reply, re.S)
        if not m:
            return Tier2Result("UNKNOWN", ms=(time.perf_counter() - t0) * 1000, checker=self.name,
                               translator_tokens=int(x["input_ids"].shape[1] + new.shape[0]),
                               detail={"error": "no code block"})
        status, log = run_sandboxed(m.group(1), self.timeout)
        hint = f"A symbolic check shows this step contradicts the problem's facts." if status == "UNSAT" else ""
        return Tier2Result(status, hint=hint, ms=(time.perf_counter() - t0) * 1000, checker=self.name,
                           translator_tokens=int(x["input_ids"].shape[1] + new.shape[0]),
                           detail={"code": m.group(1), "log": log})


class Tier2:
    def __init__(self, translator: Optional[LLMTranslator] = None):
        self.arith = ArithmeticChecker()
        self.translator = translator
        self.calls = 0
        self.translator_tokens = 0

    def check(self, problem: str, previous: list[str], step: str) -> Tier2Result:
        self.calls += 1
        r = self.arith.check(step)
        if r.status == "UNSAT" or self.translator is None:
            return r
        r2 = self.translator.check(problem, previous, step)
        self.translator_tokens += r2.translator_tokens
        return r2 if r2.status != "UNKNOWN" else r
