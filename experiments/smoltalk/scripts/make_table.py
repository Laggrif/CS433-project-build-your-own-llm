import json
from pathlib import Path

folder = Path(__file__).resolve().parent.parent / "results"

experiments = [
    ("0", "zero_v2"),
    ("0.1", "01"),
    ("0.1 (repeat)", "01_repeat"),
    ("0.25", "025"),
    ("0.5", "half"),
    ("1", "control"),
    ("2", "double"),
    ("4", "quad")
]

lines = [
    r"\begin{table}[htbp]",
    r"    \centering",
    r"    \small",
    r"    \begin{tabular}{lrrrrr}",
    r"        \toprule",
    r"        SmolTalk & MBPP & Python Math & Arithmetic & GSM8K & Overall \\",
    r"        \midrule"
]

for label, tag in experiments:
    path = folder / "results" / f"lang_200_smol_{tag}_outputs.jsonl"

    with open(path) as f:
        rows = [json.loads(line) for line in f]

    assert len(rows) == 638

    def accuracy(subset, expected):
        selected = [r for r in rows if r["subset"] == subset]
        assert len(selected) == expected
        return 100 * sum(r["correct"] for r in selected) / len(selected)

    mbpp = accuracy("mbpp_easy", 91)
    python_math = accuracy("python_math", 200)
    arithmetic = accuracy("arithmetic", 200)
    gsm8k = accuracy("gsm8k_easy", 147)

    coding = (mbpp + python_math) / 2
    math = (arithmetic + gsm8k) / 2
    overall = (coding + math) / 2

    values = [mbpp, python_math, arithmetic, gsm8k, overall]

    lines.append(
        "        " + label + " & " +
        " & ".join(f"{v:.2f}" for v in values) + r" \\"
    )

lines += [
    r"        \bottomrule",
    r"    \end{tabular}",
    r"    \caption{Validation results (\%) for different SmolTalk repetition factors.}",
    r"    \label{tab:smoltalk_results}",
    r"\end{table}"
]

output = folder / "smoltalk_table.tex"
output.write_text("\n".join(lines))

print("Table saved to:", output)
