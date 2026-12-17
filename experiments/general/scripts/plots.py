import matplotlib.pyplot as plt
import json
import re

with open("analysis/list_results.json", "r") as f:
    experiments = json.load(f)


def learning_rates():
    wd05 = ["post_sft_20261215_150201_lr06_wd50", "msft_m2", "post_sft_20261215_150201_lr10_wd50"]
    data = {tag: experiments[tag] for tag in wd05 if tag in experiments}

    plt.figure()
    values = ["0.6", "0.8", "1.0"]
    final_scores = []
    for tag, exp in data.items():
        if exp["results"].get("step_0", None) is not None and "final_score" in exp["results"]["step_0"]:
            final_scores.append(exp["results"]["step_0"].get("final_score", None))
        else:
            best_final_score = max(r["final_score"] for step, r in exp["results"].items() if "final_score" in r)
            final_scores.append(best_final_score)
    plt.plot(values, final_scores, marker='o')

    plt.xlabel("Step")
    plt.ylabel("Final Score (%)")
    plt.title("Learning Rates Comparison")
    plt.grid()
    plt.savefig("analysis/learning_rates_comparison.png")
    plt.close()


def warmdown():
    lr08 = ["post_sft_20261215_204319_tiny2_lr08_wd25", "post_sft_20261215_150201_tinygsm2_lr08_wd50", "post_sft_20261215_204319_tiny2_lr08_wd75"]
    data = {tag: experiments[tag] for tag in lr08 if tag in experiments}

    plt.figure()
    values = ["0.25", "0.5", "0.75"]
    final_scores = []
    for tag, exp in data.items():
        best_final_score = max(r["final_score"] for step, r in exp["results"].items() if "final_score" in r)
        final_scores.append(best_final_score)
    plt.plot(values, final_scores, marker='o')

    plt.xlabel("Step")
    plt.ylabel("Final Score (%)")
    plt.title("Warmdown Comparison")
    plt.grid()
    plt.savefig("analysis/warmdown_comparison.png")
    plt.close()



def mbpp():
    lr08 = ["post_sft_20261216_085638_tiny2_mbpp16_lr08_wd50", "post_sft_20261216_085638_tiny2_mbpp32_lr08_wd50", "post_sft_20261215_204319_mbpp64_tiny2_lr08_wd50", "post_sft_20261216_085638_tiny2_mbpp128_lr08_wd50"]
    lr10 = ["post_sft_20261216_085638_tiny2_mbpp32_lr10_wd50", "post_sft_20261216_085638_tiny2_mbpp64_lr10_wd50", "post_sft_20261216_085638_tiny2_mbpp128_lr10_wd50"]
    data08 = {tag: experiments[tag] for tag in lr08 if tag in experiments}
    data10 = {tag: experiments[tag] for tag in lr10 if tag in experiments}

    plt.figure()
    for data, label in [(data08, "lr=0.8"), (data10, "lr=1.0")]:
        values = ["16", "32", "64", "128"] if label == "lr=0.8" else ["32", "64", "128"]
        final_scores = []
        final_scores_math = []
        final_scores_code = []
        for tag, exp in data.items():
            best_final_score = max(r["final_score"] for step, r in exp["results"].items() if "final_score" in r)
            best_math_score = max(r["family_math"] for step, r in exp["results"].items() if "family_math" in r)
            best_code_score = max(r["family_code"] for step, r in exp["results"].items() if "family_code" in r)
            final_scores.append(best_final_score)
            final_scores_math.append(best_math_score)
            final_scores_code.append(best_code_score)
        plt.plot(values, final_scores, marker='o' if label == "lr=0.8" else 's', label=label)
        plt.plot(values, final_scores_math, marker='o' if label == "lr=0.8" else 's', linestyle='--', label=f"{label} (Python Math)")
        plt.plot(values, final_scores_code, marker='o' if label == "lr=0.8" else 's', linestyle='--', label=f"{label} (MBPP Easy)")

    plt.xlabel("Step")
    plt.ylabel("Final Score (%)")
    plt.title(f"MBPP Comparison")
    plt.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2)
    plt.grid()
    plt.savefig(f"analysis/mbpp_comparison.png", bbox_inches="tight")
    plt.close()


def metamathqa():
    metamathqa = ["msft_m2", "post_sft_20261216_195711_gsm2_meta006_split", "post_sft_20261216_195711_meta012_replace", "post_sft_20261216_195711_meta024_replace"]
    data = {tag: experiments[tag] for tag in metamathqa if tag in experiments}

    plt.figure()
    values = ["0, 4", "0.06, 2", "0.12, 0", "0.24, 0"]
    final_scores = []
    for tag, exp in data.items():
        if exp["results"].get("step_0", None) is not None and "final_score" in exp["results"]["step_0"]:
            final_scores.append(exp["results"]["step_0"].get("final_score", None))
        else:
            best_final_score = max(r["final_score"] for step, r in exp["results"].items() if "final_score" in r)
            print(f"Best final score for {tag}: {best_final_score}")
            final_scores.append(best_final_score)
    plt.plot(values, final_scores, marker='o')


    plt.xlabel("MetamathQA, gsm8k Mixture Values")
    plt.ylabel("Final Score (%)")
    plt.title("MetamathQA Comparison")
    plt.grid()
    plt.savefig("analysis/metamathqa_comparison.png")
    plt.close()

learning_rates()
warmdown()
mbpp()
metamathqa()