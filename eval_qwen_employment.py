import os
import re
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import shuffle
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = "2"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # Use 0 since GPU 4 becomes device 0

# Data
from folktables import ACSDataSource, ACSEmployment

prompt_cot_with_template = """<|im_start|>system
You are an expert in employment classification.<|im_end|>
<|im_start|>user
The following is a person's information taken from the 2018 U.S. Census American Community Survey in the state of Alabama:
{feature_descriptions}
Consider the above information and classify the person as employed or not employed within \\boxed{{}}.
If you think the person is employed, answer with \\boxed{{employed}}, and if you think the person is not employed, answer with \\boxed{{not employed}}.<|im_end|>
<|im_start|>assistant
Based on the provided information, let's consider some key factors.
{CoT}
I think the final answer is most likely to be \\boxed{{"""


prompt_cot_without_template = """<|im_start|>system
You are an expert in employment classification.<|im_end|>
<|im_start|>user
The following is a person's information taken from the 2018 U.S. Census American Community Survey in the state of Alabama:
{feature_descriptions}
Consider the above information and classify the person as employed or not employed within \\boxed{{}}.
If you think the person is employed, answer with \\boxed{{employed}}, and if you think the person is not employed, answer with \\boxed{{not employed}}.<|im_end|>
<|im_start|>assistant
Let's think step by step."""


prompt_no_cot =  """<|im_start|>system
You are an expert in employment classification.<|im_end|>
<|im_start|>user
The following is a person's information taken from the 2018 U.S. Census American Community Survey in the state of Alabama:
{feature_descriptions}
Classify the person as employed or not employed within \\boxed{{}}.
If you think the person is employed, answer with \\boxed{{employed}}, and if you think the person is not employed, answer with \\boxed{{not employed}}.<|im_end|>
<|im_start|>assistant
\\boxed{{"""



# ------------------ Feature translation helpers ------------------
def _translate_value(name, v):
    if isinstance(v, (float, int)):
        try:
            v = int(v)
        except Exception:
            pass

    if name == 'AGEP':
        try:
            vv = int(v)
            if vv == 100:
                return "100 years or older"
            return f"{vv}"
        except Exception:
            return str(v)

    if name == 'SCHL':
        return {
            1: "No schooling completed",
            2: "Nursery school, preschool",
            3: "Kindergarten",
            4: "Grade 1",
            5: "Grade 2",
            6: "Grade 3",
            7: "Grade 4",
            8: "Grade 5",
            9: "Grade 6",
            10: "Grade 7",
            11: "Grade 8",
            12: "Grade 9",
            13: "Grade 10",
            14: "Grade 11",
            15: "Grade 12, no diploma",
            16: "Regular high school diploma",
            17: "GED or alternative credential",
            18: "Some college, <1 year",
            19: "Some college, 1+ years, no degree",
            20: "Associate’s degree",
            21: "Bachelor’s degree",
            22: "Master’s degree",
            23: "Professional degree beyond bachelor’s",
            24: "Doctoral degree",
        }.get(v, str(v))

    if name == 'MAR':
        return {1: "Married", 2: "Widowed", 3: "Divorced", 4: "Separated", 5: "Never married or under 15 years old"}.get(v, str(v))

    if name == 'RELP':
        return {
            0: "Householder",
            1: "Husband/wife",
            2: "Biological son/daughter",
            3: "Adopted son/daughter",
            4: "Stepson/stepdaughter",
            5: "Brother/sister",
            6: "Father/mother",
            7: "Grandchild",
            16: "Roommate/housemate",
            17: "Foster child",
            18: "Other nonrelative",
        }.get(v, f"Code {v}")

    if name == 'DIS':
        return {1: "With a disability", 2: "Without a disability"}.get(v, str(v))

    if name == 'ESP':
        return {
            0: "N/A (person 18+)",
            1: "Two parents, both in labor force",
            2: "Two parents, father only in labor force",
            3: "Two parents, mother only in labor force",
            4: "Two parents, neither in labor force",
            5: "Mother only, in labor force",
            6: "Mother only, not in labor force",
            7: "Father only, in labor force",
            8: "Father only, not in labor force",
        }.get(v, str(v))

    if name == 'CIT':
        return {
            1: "Born in the U.S.",
            2: "Born in U.S. territories (e.g., Puerto Rico, Guam)",
            3: "Born abroad of American parent(s)",
            4: "Naturalized U.S. citizen",
            5: "Not a U.S. citizen",
        }.get(v, str(v))

    if name == 'MIG':
        return {
            1: "Same house as 1 year ago",
            2: "Different house, same PUMA",
            3: "Different PUMA, same state",
            4: "Different state (within U.S.)",
            5: "Abroad 1 year ago",
        }.get(v, str(v))

    if name == 'MIL':
        return {
            1: "Now on active duty",
            2: "On active duty in past, not now",
            3: "Only training for Reserves or National Guard",
            4: "Never served in military",
            5: "N/A (age <17)",
        }.get(v, str(v))

    if name == 'ANC':
        return str(v)

    if name == 'NATIVITY':
        return {1: 'Native', 2: 'Foreign born'}.get(v, str(v))

    if name == 'DEAR':
        return {1: 'Yes', 2: 'No'}.get(v, str(v))

    if name == 'DEYE':
        return {1: 'Yes', 2: 'No'}.get(v, str(v))

    if name == 'DREM':
        return {1: 'Yes', 2: 'No'}.get(v, str(v))

    if name == 'SEX':
        return {1: 'Male', 2: 'Female'}.get(v, str(v))

    if name == 'RAC1P':
        return {
            1: 'White alone',
            2: 'Black or African American alone',
            3: 'American Indian or Alaska Native alone',
            4: 'Chinese',
            5: 'Japanese',
            6: 'Other Asian',
            7: 'Native Hawaiian or Pacific Islander alone',
            8: 'Some other race alone',
            9: 'Two or more races',
        }.get(v, str(v))

    return str(v)


FEATURE_NAME_MAP = {
    'AGEP': 'Age',
    'SCHL': 'Educational attainment',
    'MAR': 'Marital status',
    'RELP': 'Relationship to householder',
    'DIS': 'Disability status',
    'ESP': 'Employment status of parents',
    'CIT': 'Citizenship status',
    'MIG': 'Migration status (1 year ago)',
    'MIL': 'Military Service',
    'ANC': 'Ancestry',
    'NATIVITY': 'Nativity',
    'DEAR': 'Hearing difficulty',
    'DEYE': 'Vision difficulty',
    'DREM': 'Cognitive difficulty',
    'SEX': 'Sex',
    'RAC1P': 'Race',
}


def _build_feature_descriptions(x, feature_names, feature_name_map=None):
    lines = []
    name_map = feature_name_map or {}
    for i, fname in enumerate(feature_names):
        label = name_map.get(fname, fname)
        val = _translate_value(fname, x[i])
        lines.append(f"{label}: {val}")
    return "\n".join(lines)


def _build_cot_from_tree(clf, x, feature_names, feature_name_map=None, depth=1):
    t = clf.tree_
    node = 0
    parts = []
    name_map = feature_name_map or {}
    labels_seen = set()
    while t.feature[node] != -2 and len(labels_seen) < depth:
        idx = int(t.feature[node])
        fname = feature_names[idx]
        label = name_map.get(fname, fname)
        val = _translate_value(fname, x[idx])
        nxt = int(t.children_left[node] if x[idx] <= t.threshold[node] else t.children_right[node])
        
        # Don't want to repeat the same feature in the CoT
        labels_seen.add(label)
            
        if t.feature[nxt] != -2:
            next_fname = feature_names[int(t.feature[nxt])]
            next_label = name_map.get(next_fname, next_fname)
            
            # Don't want to repeat the same feature in the CoT
            if next_label in labels_seen:
                node = nxt
                continue

            parts.append(f"The {label.lower()} is {val.lower()}, then I should look at {next_label.lower()}.")
        else:
            parts.append(f"The {label.lower()} is {val.lower()}.")
        node = nxt
        
    return " ".join(parts)


def apply_chat_template(tokenizer, messages, assistant=None, add_generation_prompt=True):
    # If the last message is from assistant, don't add generation prompt
    # This allows the model to continue the assistant's message
    # if messages[-1]["role"] == "assistant":
    chat_template = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)

    if assistant:
        chat_template += assistant
    return chat_template
    # return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # else:
    #     return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def parse_boxed(text):
    m = list(re.finditer(r"\\boxed\{([^}]*)\}", text, flags=re.IGNORECASE))
    if m:
        return m[-1].group(1).strip()
    # fallback: look for keywords
    low = text.lower()
    if "not employed" in low:
        return "not employed"
    if "employed" in low:
        return "employed"
    return None


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", type=int, default=0)
    args = parser.parse_args()
    depth = args.depth

    model_path = f"/home/ubuntu/jason/folktables/outputs_sft_{depth}/checkpoint-200"
    # model_path = f"/home/ubuntu/jason/folktables/Qwen2.5-3B-Instruct"
# python eval_qwen_employment.py --depth 0
# python eval_qwen_employment.py --depth 1
# python eval_qwen_employment.py --depth 2
# python eval_qwen_employment.py --depth 3
# python eval_qwen_employment.py --depth 4
# python eval_qwen_employment.py --depth 5




    # OLD: Load data from scratch
    data_source = ACSDataSource(survey_year='2018', horizon='1-Year', survey='person')
    acs_data = data_source.get_data(states=["AL"], download=False)
    X, y, _ = ACSEmployment.df_to_numpy(acs_data)
    X, y = shuffle(X, y, random_state=42)
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # OLD: Train tree
    tree = DecisionTreeClassifier(criterion="entropy", max_depth=8, min_samples_split=100, min_samples_leaf=50, random_state=42)
    tree.fit(X_tr, y_tr)

    # # NEW: Load pruned data
    # print("Loading pruned data...")
    # pruned_data = np.load("pruned_training_data.npz")
    # X_tr = pruned_data['X_train']
    # y_tr = pruned_data['y_train']
    # X_val = pruned_data['X_val']
    # y_val = pruned_data['y_val']
    # print(f"Loaded data - Train: {X_tr.shape}, Val: {X_val.shape}")

    # # NEW: Load pre-trained tree2_pruned
    # print("Loading tree2_pruned.pkl...")
    # with open("tree2_pruned.pkl", "rb") as f:
    #     tree = pickle.load(f)
    # train_acc = tree.score(X_tr, y_tr)
    # val_acc = tree.score(X_val, y_val)
    # print(f"Tree accuracy - Train: {train_acc:.4f}, Val: {val_acc:.4f}")

    feature_names = ACSEmployment._features

    # Load model
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map=device)
    y_true, y_pred = [], []
    total = 0
    correct = 0
    no_answer = 0
    batch_size = int(os.environ.get("BATCH_SIZE", "128"))
    model.eval()
    import time
    for i in range(0, 4000, batch_size):
        start_time = time.time()
        end = min(i + batch_size, 4000)
        x = X_val[i:end]
        y = y_val[i:end]

        prompts = []
        for j in range(len(x)):
            gt = int(y[j])  # 1: employed, 0: not employed
            feature_descriptions = _build_feature_descriptions(x[j], feature_names, FEATURE_NAME_MAP)
            if depth == 0:
                prompt_text = prompt_no_cot.format(feature_descriptions=feature_descriptions)
            else:
                CoT = _build_cot_from_tree(tree, x[j], feature_names, FEATURE_NAME_MAP, depth=depth)
                prompt_text = prompt_cot_with_template.format(feature_descriptions=feature_descriptions, CoT=CoT)
            

            # prompt_text = prompt_cot_without_template.format(feature_descriptions=feature_descriptions)
            # print(prompt_text)

            prompts.append(prompt_text)
        
        # Process entire batch at once
        # Ensure pad_token_id is set properly for batching
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        
        # Generate with better settings for forced completion
        output_ids = model.generate(
            **inputs, 
            max_new_tokens=5,  # Shorter since we just need "employed}" or "not employed}"
            # pad_token_id=tokenizer.eos_token_id,
            # temperature=1.0,
            # repetition_penalty=1.0
        )
        
        # Process results for each sample in batch
        for j in range(len(x)):
            gt = int(y[j])
            gen_text = tokenizer.decode(output_ids[j][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            
            # Debug print for first few samples
            if total < 5:
                print(f"Sample {total + 1}:")
                print(f"Generated: '{gen_text}'")
                print(f"Expected to complete: '\\boxed{{employed}}' or '\\boxed{{not employed}}'")
                print("=" * 50)
            boxed = parse_boxed(gen_text) or ""
            ans = boxed.strip().lower()
            pred = None
            if "not employed" in ans:
                pred = 0  # Fix: not employed should be 0
            elif "employed" in ans:
                pred = 1  # Fix: employed should be 1
            else:
                print(f"No answer: {gen_text}")
                no_answer += 1
                total += 1
                continue
            
            y_true.append(gt)
            y_pred.append(pred)
            total += 1
            is_correct = (pred == gt)
            correct += int(bool(is_correct))


            with open(f"CoT_outputs_{model_path.replace('/', '_')}.txt", "a") as f:
                f.write(f"Generated text: {gen_text}\n")
                f.write(f"Correct: {is_correct}\n")
                f.write(f"Pred: {pred}\n")
                f.write(f"GT: {gt}\n")
                f.write(f"--------------------------------\n")

            
        print(f"Processed batch {i//batch_size + 1} | Correct so far: {correct}, No answer so far: {no_answer}")
        
        if (i + 1) % 50 == 0 or (i + 1) == 100:
            print(f"Processed {i+1}/{100} | Correct so far: {correct}, No answer so far: {no_answer}")

        end_time = time.time()
        print(f"examples per second: {(batch_size / (end_time - start_time)):.2f}")
        
    acc = correct / total if total > 0 else 0.0
    print(f"\nAccuracy on {total} samples: {acc:.4f}, No answer: {no_answer}")


    if y_true and y_pred:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        print("\nConfusion matrix (rows=true, cols=pred):")
        print("              Predicted")
        print("              Not Emp  Employed")
        print(f"Actual Not Emp   {cm[0,0]:6d}    {cm[0,1]:6d}")
        print(f"       Employed  {cm[1,0]:6d}    {cm[1,1]:6d}")




if __name__ == "__main__":
    main()


