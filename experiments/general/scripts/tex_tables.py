import json

with open("analysis/list_results.json", "r") as f:
    experiments = json.load(f)

# Create a latex table with the experiments on the rows and the metrics on the columns (mbpp, python_math, arithmetic, gsm8k, overall)
def mbpp():
    lr08 = ["post_sft_20261216_085638_tiny2_mbpp16_lr08_wd50", "post_sft_20261216_085638_tiny2_mbpp32_lr08_wd50", "post_sft_20261215_204319_mbpp64_tiny2_lr08_wd50", "post_sft_20261216_085638_tiny2_mbpp128_lr08_wd50"]
    lr10 = ["post_sft_20261216_085638_tiny2_mbpp32_lr10_wd50", "post_sft_20261216_085638_tiny2_mbpp64_lr10_wd50", "post_sft_20261216_085638_tiny2_mbpp128_lr10_wd50"]
    data08 = {tag: experiments[tag] for tag in lr08 if tag in experiments}
    data10 = {tag: experiments[tag] for tag in lr10 if tag in experiments}

    lines = [
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \small",
        r"    \begin{tabular}{lrrrrr}",
        r"        \toprule",
        r"        SmolTalk & MBPP & Python Math & Arithmetic & GSM8K & Overall \\",
        r"        \midrule"
    ]

    for data, label in [(data08, "lr=0.8"), (data10, "lr=1.0")]:
        for tag, exp in data.items():
            steps = []
            final_scores = []
            for step, results in exp["results"].items():
                if step == "step_0":
                    continue
                if "final_score" in results:
                    steps.append(int(step.split("_")[-1]))
                    final_scores.append(results["final_score"])
            if steps:
                best_step = steps[final_scores.index(max(final_scores))]
                best_final_score = max(final_scores)
                lines.append(
                    "        " + "MBPPx" + tag.split("mbpp")[1].split("_")[0] + f" {label}" + " & " +
                    # Steps are 6 digits, so we need to format them with leading zeros
                    " & ".join(f"{exp['results'][f'step_{best_step:06d}'][metric]:.2f}" for metric in ["mbpp_easy", "python_math", "arithmetic", "gsm8k_easy"]) +
                    f" & {best_final_score:.2f} \\\\"
                )

    lines.append(r"        \bottomrule")
    lines.append(r"    \end{tabular}")
    lines.append(r"    \caption{MBPP Results}")
    lines.append(r"    \label{tab:mbpp}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


with open("analysis/mbpp_table.tex", "w") as f:
    f.write(mbpp())


def TinyGSM():
    tinygsm = ["msft_m2", "post_sft_20261215_150201_tinygsm2_lr08_wd50", "post_sft_20261215_204319_tiny3_lr08_wd50"]
    data = {tag: experiments[tag] for tag in tinygsm if tag in experiments}

    lines = [
        r"\begin{table}[htbp]",
        r"    \centering",
        r"    \small",
        r"    \begin{tabular}{lrrrrr}",
        r"        \toprule",
        r"        SmolTalk & MBPP & Python Math & Arithmetic & GSM8K & Overall \\",
        r"        \midrule"
    ]

    for tag, exp in data.items():
        steps = []
        final_scores = []
        for step, results in exp["results"].items():
            if step == "step_0" and "final_score" in results:
                steps.append(0)
                final_scores.append(exp["results"]["step_0"].get("final_score", None))
            if "final_score" in results:
                steps.append(int(step.split("_")[-1]))
                final_scores.append(results["final_score"])
        if steps:
            best_step = steps[final_scores.index(max(final_scores))]
            if best_step != 0:
                best_step = f"step_{best_step:06d}"
            else:
                best_step = "step_0"
            best_final_score = max(final_scores)
            lines.append(
                "        " + "TinyGSMx" + ("2" if "tinygsm" in tag else "3" if "tiny" in tag else "1") + " & " +
                # Steps are 6 digits, so we need to format them with leading zeros
                " & ".join(f"{exp['results'][best_step][metric]:.2f}" for metric in ["mbpp_easy", "python_math", "arithmetic", "gsm8k_easy"]) +
                f" & {best_final_score:.2f} \\\\"
            )

    lines.append(r"        \bottomrule")
    lines.append(r"    \end{tabular}")
    lines.append(r"    \caption{MBPP Results}")
    lines.append(r"    \label{tab:mbpp}")
    lines.append(r"\end{table}")

    return "\n".join(lines)

with open("analysis/tinygsm_table.tex", "w") as f:
    f.write(TinyGSM())
