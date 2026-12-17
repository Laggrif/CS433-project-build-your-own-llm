import json
import os

experiments = {}

"""
              code/mbpp_easy:   0.00%  (n=91)
            code/python_math:  61.50%  (n=200)
             math/arithmetic:   0.50%  (n=200)
             math/gsm8k_easy:  10.20%  (n=147)
                 family code:  30.75%
                 family math:   5.35%
                 FINAL SCORE:  18.05
"""

for experiment in os.listdir("run/chatsft_checkpoints"):
    if not os.path.isfile(os.path.join("run/chatsft_checkpoints", experiment)):
        for file in os.listdir(os.path.join("run/chatsft_checkpoints", experiment)):
            if file.endswith(".json"):
                with open(os.path.join("run/chatsft_checkpoints", experiment, file), "r") as f:
                    data = json.load(f)["user_config"]

                if data["output_tag"] is None:
                    data["output_tag"] = data["model_tag"]
                experiments[data["output_tag"]] = {}
                experiments[data["output_tag"]]["config"] = {
                    "lr": data.get("init_lr_frac", None),
                    "warmdown_ratio": data.get("warmdown_ratio", None),
                    "mixture": data.get("mixture", None),
                }

                experiments[data["output_tag"]]["results"] = {}
                experiments[data["output_tag"]]["details"] = {}
                for log_file in os.listdir("logs"):
                    if log_file.startswith(data["output_tag"]):
                        if  ("_eval_" in log_file):
                            step = log_file.split("_eval_")[-1].split(".log")[0]
                        elif log_file.startswith("msft"):
                            step = "0"
                        experiments[data["output_tag"]]["results"]["step_" + step] = {}
                        with open(os.path.join("logs", log_file), "r", encoding="utf-8") as lf:
                            for line in lf.readlines():
                                line = line.strip()
                                if line.startswith("code/mbpp_easy:"):
                                    mbpp_easy = line.split(":")[1].split("%")[0].strip()
                                    experiments[data["output_tag"]]["results"]["step_" + step]["mbpp_easy"] = float(mbpp_easy)
                                elif line.startswith("code/python_math:"):
                                    python_math = line.split(":")[1].split("%")[0].strip()
                                    experiments[data["output_tag"]]["results"]["step_" + step]["python_math"] = float(python_math)
                                elif line.startswith("math/arithmetic:"):
                                    arithmetic = line.split(":")[1].split("%")[0].strip()
                                    experiments[data["output_tag"]]["results"]["step_" + step]["arithmetic"] = float(arithmetic)
                                elif line.startswith("math/gsm8k_easy:"):
                                    gsm8k_easy = line.split(":")[1].split("%")[0].strip()
                                    experiments[data["output_tag"]]["results"]["step_" + step]["gsm8k_easy"] = float(gsm8k_easy)
                                elif line.startswith("family code:"):
                                    family_code = line.split(":")[1].split("%")[0].strip()
                                    experiments[data["output_tag"]]["results"]["step_" + step]["family_code"] = float(family_code)
                                elif line.startswith("family math:"):
                                    family_math = line.split(":")[1].split("%")[0].strip()
                                    experiments[data["output_tag"]]["results"]["step_" + step]["family_math"] = float(family_math)
                                elif line.startswith("FINAL SCORE:"):
                                    final_score = line.split(":")[1].strip()
                                    experiments[data["output_tag"]]["results"]["step_" + step]["final_score"] = float(final_score)
                    
                        outputs_file = os.path.join("results", log_file.replace(".log", "_outputs.jsonl").replace("_eval_", "_step_"))
                        if not os.path.exists(outputs_file):
                            results = None
                        else:
                            with open(outputs_file, "r") as f:
                                rows = [json.loads(line) for line in f]

                            subset = ["arithmetic", "gsm8k_easy", "mbpp_easy", "python_math"]
                            results = {}
                            for s in subset:
                                filtered_rows = [row for row in rows if row["subset"] == s]
                                if filtered_rows:
                                    results[s] = {}
                                    correct_count = sum(1 for row in filtered_rows if row["correct"])
                                    accuracy = (correct_count / len(filtered_rows)) * 100
                                    results[s]["accuracy"] = accuracy
                                    results[s]["no_response"] = sum(1 for row in filtered_rows if row["extracted"] is None)
                                    results[s]["right"] = correct_count
                                    results[s]["wrong"] = sum(1 for row in filtered_rows if not row["correct"]) - results[s]["no_response"]
                                    results[s]["over_allowance"] = sum(1 for row in filtered_rows if row["over_allowance"])
                                else:
                                    results[s] = None
                        experiments[data["output_tag"]]["details"]["step_" + step] = results

                # sort the steps in ascending order
                experiments[data["output_tag"]]["results"] = dict(sorted(experiments[data["output_tag"]]["results"].items(), key=lambda x: int(x[0].split("_")[-1])))
                experiments[data["output_tag"]]["details"] = dict(sorted(experiments[data["output_tag"]]["details"].items(), key=lambda x: int(x[0].split("_")[-1])))
                
                break



with open("analysis/list_results.json", "w") as f:
    json.dump(experiments, f, indent=4)
