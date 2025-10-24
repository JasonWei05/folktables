import os
import json
import numpy as np
import pickle
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.utils import shuffle
import matplotlib.pyplot as plt

from folktables import ACSDataSource, ACSEmployment


def main():
    # Load ACS data (same as in make_sft_data.py)
    data_source = ACSDataSource(survey_year='2018', horizon='1-Year', survey='person')
    acs_data = data_source.get_data(states=["AL"], download=False)
    X, y, _ = ACSEmployment.df_to_numpy(acs_data)
    X, y = shuffle(X, y, random_state=42)

    print(f"Full dataset shape: X={X.shape}, y={y.shape}")
    print(f"Label distribution: employed={y.sum()}, not employed={len(y) - y.sum()}")
    print(f"Employed rate: {y.mean():.4f}")

    # Train the first tree on full data
    tree1 = DecisionTreeClassifier(
        criterion="entropy", 
        max_depth=8, 
        min_samples_split=100, 
        min_samples_leaf=50, 
        random_state=42
    )
    tree1.fit(X, y)
    
    # Evaluate first tree
    train_acc1 = tree1.score(X, y)
    print(f"\nFirst tree performance on full data:")
    print(f"  Accuracy: {train_acc1:.4f}")

    # Save the first tree
    tree1_path = "tree1_original.pkl"
    with open(tree1_path, "wb") as f:
        pickle.dump(tree1, f)
    print(f"\nSaved first tree to {tree1_path}")

    # Visualize and save tree1
    feature_names = ACSEmployment._features
    class_names = ['Not Employed', 'Employed']
    
    tree1_png_path = "tree1_original.png"
    plt.figure(figsize=(40, 20))
    plot_tree(tree1, 
              feature_names=feature_names,
              class_names=class_names,
              filled=True,
              rounded=True,
              fontsize=10)
    plt.savefig(tree1_png_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved tree1 visualization to {tree1_png_path}")

    # Get leaf node assignments for all examples
    leaf_ids = tree1.apply(X)
    print(f"\nNumber of unique leaf nodes: {len(np.unique(leaf_ids))}")

    # For each leaf, find majority label
    leaf_to_indices = {}
    for idx, leaf_id in enumerate(leaf_ids):
        if leaf_id not in leaf_to_indices:
            leaf_to_indices[leaf_id] = []
        leaf_to_indices[leaf_id].append(idx)

    # Determine majority label for each leaf
    leaf_to_majority_label = {}
    pruned_stats = []
    
    for leaf_id, indices in leaf_to_indices.items():
        labels = y[indices]
        label_counts = Counter(labels)
        majority_label = label_counts.most_common(1)[0][0]
        leaf_to_majority_label[leaf_id] = majority_label
        
        pruned_stats.append({
            'leaf_id': int(leaf_id),
            'total': len(indices),
            'kept': sum(1 for idx in indices if y[idx] == majority_label),
            'removed': sum(1 for idx in indices if y[idx] != majority_label),
            'majority_label': int(majority_label)
        })

    # Prune: keep only majority label examples from each leaf
    indices_to_keep = []
    for idx, leaf_id in enumerate(leaf_ids):
        majority_label = leaf_to_majority_label[leaf_id]
        if y[idx] == majority_label:
            indices_to_keep.append(idx)

    indices_to_keep = np.array(indices_to_keep)
    X_pruned = X[indices_to_keep]
    y_pruned = y[indices_to_keep]

    print(f"\nPruning statistics:")
    print(f"  Original size: {len(X)}")
    print(f"  Pruned size: {len(X_pruned)}")
    print(f"  Removed: {len(X) - len(X_pruned)} examples ({100 * (len(X) - len(X_pruned)) / len(X):.2f}%)")
    print(f"  Pruned label distribution: employed={y_pruned.sum()}, not employed={len(y_pruned) - y_pruned.sum()}")
    print(f"  Pruned employed rate: {y_pruned.mean():.4f}")

    # Save pruning statistics
    pruning_stats_path = "pruning_statistics.json"
    with open(pruning_stats_path, "w") as f:
        json.dump({
            'original_size': int(len(X)),
            'pruned_size': int(len(X_pruned)),
            'removed': int(len(X) - len(X_pruned)),
            'removal_rate': float((len(X) - len(X_pruned)) / len(X)),
            'leaf_statistics': pruned_stats
        }, f, indent=2)
    print(f"\nSaved pruning statistics to {pruning_stats_path}")

    # Train second tree on pruned data
    tree2 = DecisionTreeClassifier(
        criterion="entropy", 
        max_depth=8, 
        min_samples_split=100, 
        min_samples_leaf=50, 
        random_state=42
    )
    tree2.fit(X_pruned, y_pruned)

    # Evaluate second tree on pruned data
    train_acc2 = tree2.score(X_pruned, y_pruned)
    print(f"\nSecond tree (trained on pruned data) performance:")
    print(f"  Accuracy on pruned data: {train_acc2:.4f}")

    # Save the second tree
    tree2_path = "tree2_pruned.pkl"
    with open(tree2_path, "wb") as f:
        pickle.dump(tree2, f)
    print(f"\nSaved second tree to {tree2_path}")

    # Visualize and save tree2
    tree2_png_path = "tree2_pruned.png"
    plt.figure(figsize=(40, 20))
    plot_tree(tree2, 
              feature_names=feature_names,
              class_names=class_names,
              filled=True,
              rounded=True,
              fontsize=10)
    plt.savefig(tree2_png_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved tree2 visualization to {tree2_png_path}")

    # Now split the pruned data into train/val and save
    X_tr_pruned, X_val_pruned, y_tr_pruned, y_val_pruned = train_test_split(
        X_pruned, y_pruned, test_size=0.2, random_state=42, stratify=y_pruned
    )

    print(f"\nSplit pruned data:")
    print(f"  Train: X={X_tr_pruned.shape}, y={y_tr_pruned.shape}")
    print(f"  Val: X={X_val_pruned.shape}, y={y_val_pruned.shape}")
    print(f"  Train employed rate: {y_tr_pruned.mean():.4f}")
    print(f"  Val employed rate: {y_val_pruned.mean():.4f}")

    # Save pruned data with train/val split
    pruned_data_path = "pruned_training_data.npz"
    np.savez(
        pruned_data_path,
        X_train=X_tr_pruned,
        y_train=y_tr_pruned,
        X_val=X_val_pruned,
        y_val=y_val_pruned
    )
    print(f"\nSaved pruned train/val data to {pruned_data_path}")

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Original tree:")
    print(f"  Trained on: {len(X)} examples")
    print(f"  Accuracy: {train_acc1:.4f}")
    print(f"\nPruned tree:")
    print(f"  Trained on: {len(X_pruned)} examples ({100 * len(X_pruned) / len(X):.2f}% of original)")
    print(f"  Accuracy: {train_acc2:.4f}")
    print(f"\nFinal train/val split:")
    print(f"  Train: {len(X_tr_pruned)} examples")
    print(f"  Val: {len(X_val_pruned)} examples")
    print(f"\nFiles saved:")
    print(f"  - {tree1_path} (tree trained on original full data)")
    print(f"  - {tree1_png_path} (visualization of tree1)")
    print(f"  - {tree2_path} (tree trained on pruned full data)")
    print(f"  - {tree2_png_path} (visualization of tree2)")
    print(f"  - {pruned_data_path} (pruned data with train/val split)")
    print(f"  - {pruning_stats_path} (pruning statistics)")


if __name__ == "__main__":
    main()
