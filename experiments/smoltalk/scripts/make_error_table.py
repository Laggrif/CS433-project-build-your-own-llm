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
    r"    \begin{tabular}{lrrrr}",
    r"        \toprule",
    r"        SmolTalk & Correct & Wrong & Missing & Loops \\",
    r"        \midrule"
]

for label, tag in experiments:
    path = folder / "results" / f"lang_200_smol_{tag}_outputs.jsonl"

    with open(path) as f:
        rows = [json.loads(line) for line in f]

    rows = [r for r in rows if r["subset"] == "arithmetic"]

    assert len(rows) == 200

    correct = sum(r["correct"] for r in rows)

    missing = sum(r["extracted"] is None for r in rows)

    wrong = sum(
        not r["correct"] and r["extracted"] is not None
        for r in rows
    )

    loops = sum(
        r["output"].lower().count("to find the number of ways") >= 5
        for r in rows
    )

    assert correct + wrong + missing == 200

    lines.append(
        f"        {label} & {correct} & {wrong} & "
        f"{missing} & {loops}" + r" \\"
    )

lines += [
    r"        \bottomrule",
    r"    \end{tabular}",
    r"    \caption{Error analysis on the 200 arithmetic validation problems.}",
    r"    \label{tab:smoltalk_errors}",
    r"\end{table}"
]

output = folder / "smoltalk_errors.tex"
output.write_text("\n".join(lines))

print("Table saved to:", output)
