import os
import json
import numpy as np
import pickle
from sklearn.tree import DecisionTreeClassifier

from folktables import ACSEmployment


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


def main():
    depth = 5
    train_sft_data_path = f"train_sft_data_pruned_depth_{depth}.jsonl"
    max_samples_env = os.environ.get("MAX_TRAIN_SAMPLES", "0")
    max_samples = int(max_samples_env) if max_samples_env.isdigit() else 0

    # Load pruned data
    print("Loading pruned training data...")
    pruned_data = np.load("pruned_training_data.npz")
    X_tr = pruned_data['X_train']
    y_tr = pruned_data['y_train']
    X_val = pruned_data['X_val']
    y_val = pruned_data['y_val']

    # Get stats
    print(f"X_tr.shape: {X_tr.shape}")
    print(f"y_tr.shape: {y_tr.shape}")
    print(f"X_val.shape: {X_val.shape}")
    print(f"y_val.shape: {y_val.shape}")
    print(f"y_tr.mean(): {y_tr.mean()}")
    print(f"y_val.mean(): {y_val.mean()}")
    print(f"unemployed rate: {y_tr.mean()}")
    print(f"employed rate: {1 - y_tr.mean()}")

    # Load tree2_pruned
    print("\nLoading tree2_pruned.pkl...")
    with open("tree2_pruned.pkl", "rb") as f:
        tree = pickle.load(f)
    
    # Evaluate loaded tree
    train_acc = tree.score(X_tr, y_tr)
    val_acc = tree.score(X_val, y_val)
    print(f"Tree accuracy - Train: {train_acc:.4f}, Val: {val_acc:.4f}")

    feature_names = ACSEmployment._features

    # Prepare training subset
    count = 0

    with open(train_sft_data_path, "w", encoding="utf-8") as f:
        for i in range(len(X_tr)):
            x = X_tr[i]
            gt = int(y_tr[i])  # 1 employed, 0 not employed

            feature_descriptions = _build_feature_descriptions(x, feature_names, FEATURE_NAME_MAP)
            

            # Per your prompt: assistant must put inverted label inside the box
            final_box = "employed" if gt == 1 else "not employed"
            
            if depth == 0:
                messages = [
                    {"role": "system", "content": "You are an expert in employment classification."},
                    {"role": "user", "content": f"The following is a person's information taken from the 2018 U.S. Census American Community Survey in the state of Alabama:\n{feature_descriptions}\nClassify the person as employed or not employed within \\boxed{{}}.\nIf you think the person is employed, answer with \\boxed{{employed}}, and if you think the person is not employed, answer with \\boxed{{not employed}}."},
                    {"role": "assistant", "content": f"\\boxed{{{final_box}}}"},
                ]
            else:
                CoT = _build_cot_from_tree(tree, x, feature_names, FEATURE_NAME_MAP, depth=depth)
                messages = [
                    {"role": "system", "content": "You are an expert in employment classification."},
                    {"role": "user", "content": f"The following is a person's information taken from the 2018 U.S. Census American Community Survey in the state of Alabama:\n{feature_descriptions}\nConsider the above information and classify the person as employed or not employed within \\boxed{{}}.\nIf you think the person is employed, answer with \\boxed{{employed}}, and if you think the person is not employed, answer with \\boxed{{not employed}}."},
                    {"role": "assistant", "content": f"Based on the provided information, let's consider some key factors.\n{CoT}\nI think the final answer is more likely to be \\boxed{{{final_box}}}."}
                ]

            rec = {
                "messages": messages,
                "meta": {
                    "label": int(gt),
                    "split": "train",
                    "index": int(i),
                },
            }

            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1

    print(f"\nWrote {count} SFT examples to {train_sft_data_path}")
    print(f"Using pruned data from tree2_pruned.pkl")

   

if __name__ == "__main__":
    main()


