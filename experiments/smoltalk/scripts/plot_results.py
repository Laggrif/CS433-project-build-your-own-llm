import json
from pathlib import Path
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent.parent / "results"

experiments = {
    0: ["zero_v2"],
    0.1: ["01", "01_repeat"],
    0.25: ["025"],
    0.5: ["half"],
    1: ["control"],
    2: ["double"],
    4: ["quad"]
}

def read_scores(tag):
    path = folder / f"lang_200_smol_{tag}_outputs.jsonl"

    with open(path) as f:
        rows = [json.loads(line) for line in f]

    assert len(rows) == 638, f"Incomplete evaluation: {tag}"

    def accuracy(subset, expected):
        selected = [r for r in rows if r["subset"] == subset]
        assert len(selected) == expected
        return 100 * sum(r["correct"] for r in selected) / len(selected)

    coding = (
        accuracy("mbpp_easy", 91) +
        accuracy("python_math", 200)
    ) / 2

    math = (
        accuracy("arithmetic", 200) +
        accuracy("gsm8k_easy", 147)
    ) / 2

    overall = (coding + math) / 2

    print(f"{tag}: Overall={overall:.2f}, "
          f"Code={coding:.2f}, Math={math:.2f}")

    return overall, coding, math

overall, coding, math = [], [], []

for weight, tags in experiments.items():
    scores = [read_scores(tag) for tag in tags]

    # Average repeated experiments
    overall.append(sum(s[0] for s in scores) / len(scores))
    coding.append(sum(s[1] for s in scores) / len(scores))
    math.append(sum(s[2] for s in scores) / len(scores))

plt.figure(figsize=(7, 4))

plt.plot(experiments.keys(), overall, "o-", label="Overall")
plt.plot(experiments.keys(), coding, "s--", label="Coding")
plt.plot(experiments.keys(), math, "^--", label="Math")

plt.xlabel("Relative SmolTalk repetition factor")
plt.ylabel("Validation score (%)")
plt.xticks(
    list(experiments.keys()),
    [f"{x:g}" for x in experiments.keys()],
    rotation=45
)
plt.ylim(bottom=0)
plt.grid(alpha=0.2)
plt.legend()
plt.tight_layout()

plt.savefig(folder.parent / "smoltalk_results.pdf")
plt.show()
