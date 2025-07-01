import os
import sys

sys.path.append('../modules')
import torch
import torch.nn as nn
from network import AdMGILMoEGatingByGraph

try:
    from image_graph_dataset import create_dataloaders
except:
    from ..modules.image_graph_dataset import create_dataloaders

import numpy as np
from tqdm import tqdm
import json
from icecream import ic
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

ic.disable()


def get_model_path(MODEL_OUTPUT_DIR):
    return os.path.join(MODEL_OUTPUT_DIR, 'model.pth')


def inference(model, data_loader, device):
    model.eval()
    all_logits = []
    slide_list = []
    labels_dict = {}
    instance_coord_contribution_dict = {}

    with torch.no_grad():
        for i, batch in enumerate(tqdm(data_loader, desc='Inference')):
            batch = batch.to(device)
            Y_logits, patch_logits_list, gating_weight_list = model(batch, return_mask_applied_attention=True)
            all_logits.extend(Y_logits.cpu().numpy())
            slide_list.extend(batch.slide_id)
            bag_labels = batch.bag_label.cpu().numpy()

            instance_coord = batch.instance_coord.cpu().numpy()
            # (バッチサイズ * パッチ数, 2) -> (バッチサイズ, パッチ数, 2)
            instance_coord = instance_coord.reshape((len(batch.slide_id), -1, 2)).tolist()
            for i in range(len(batch.slide_id)):
                slide_id = batch.slide_id[i]
                patch_logit = patch_logits_list[i]
                gating_weight = gating_weight_list[i]
                coord = instance_coord[i]
                if slide_id not in labels_dict:
                    labels_dict[slide_id] = bag_labels[i]
                if slide_id not in instance_coord_contribution_dict:
                    instance_coord_contribution_dict[slide_id] = {'coord': [], 'contribution': [], 'pred': None,
                                                                  'label': bag_labels[i],
                                                                  'gating_weight': []}
                instance_coord_contribution_dict[slide_id]['coord'].extend(coord)
                instance_coord_contribution_dict[slide_id]['contribution'].extend(patch_logit)
                instance_coord_contribution_dict[slide_id]['gating_weight'].extend(gating_weight)

    for slide_id in tqdm(slide_list, desc='Aggregating'):
        logits = [all_logits[i] for i in range(len(all_logits)) if slide_list[i] == slide_id]
        logits = np.array(logits)
        pred = np.argmax(np.sum(logits, axis=0))
        instance_coord_contribution_dict[slide_id]['pred'] = pred

    return instance_coord_contribution_dict


def save_inference_results(instance_coord_contribution_dict, seed, save_dir, subtype_names):
    """Save inference results to JSON files"""
    for slide_id, info in tqdm(instance_coord_contribution_dict.items(), desc='Saving'):
        pred_idx = info['pred']
        label_idx = info['label']
        coord = info['coord']
        contribution = info['contribution']
        gating_weight = info['gating_weight']

        if pred_idx == label_idx:
            saving_path = os.path.join(save_dir, f'seed_{seed}', 'correct',
                                       subtype_names[label_idx],
                                       f'{slide_id}.json')
        else:
            saving_path = os.path.join(save_dir, f'seed_{seed}', 'incorrect',
                                       subtype_names[label_idx],
                                       f'{slide_id}.json')

        os.makedirs(os.path.dirname(saving_path), exist_ok=True)
        with open(saving_path, 'w') as f:
            json.dump({'coord': coord, 'contribution': contribution,
                       'gating_weight': gating_weight,
                       'pred': int(pred_idx), 'label': int(label_idx)}, f)


def compute_confusion_matrix(true_labels, predictions):
    return confusion_matrix(true_labels, predictions, normalize='true')


def evaluate_results(result_dir, subtype_names, seeds):
    """Evaluate inference results and compute metrics"""
    NUM_CLASSES = len(subtype_names)

    correct_labels_all = []
    pred_labels_all = []
    pred_probs_all = []

    with tqdm(total=len(seeds) * 2 * len(subtype_names), desc='Loading results') as pbar:
        for seed in seeds:
            correct_labels = []
            pred_labels = []
            prob_scores = []

            for label in subtype_names:
                for result in ['correct', 'incorrect']:
                    json_dir = os.path.join(result_dir, f'seed_{seed}', result, label)
                    if not os.path.exists(json_dir):
                        pbar.update(1)
                        continue

                    for json_file in os.listdir(json_dir):
                        with open(os.path.join(json_dir, json_file), 'r') as f:
                            data = json.load(f)

                        # 正解ラベル
                        gt_label = subtype_names.index(label)
                        correct_labels.append(gt_label)

                        # 平均ロジットを計算
                        avg_logit = np.mean(data['contribution'], axis=0)  # shape: (3,)
                        # ソフトマックスを取って予測確率を計算
                        exp_logit = np.exp(avg_logit)
                        prob = exp_logit / np.sum(exp_logit)
                        prob_scores.append(prob)

                        # 予測ラベル
                        if result == 'correct':
                            # correct ディレクトリでは pred = gt_label
                            pred_labels.append(gt_label)
                        else:
                            # incorrect ディレクトリでは pred は JSON 内に書いてある
                            pred_labels.append(data['pred'])

                pbar.update(1)

            correct_labels_all.append(correct_labels)
            pred_labels_all.append(pred_labels)
            pred_probs_all.append(prob_scores)

    cfm_list = []
    acc_list = []
    f1_list = []

    # シードごとに混動行列・Accuracy・F1 (macro) を計算
    for seed_idx in range(len(seeds)):
        cfm = compute_confusion_matrix(correct_labels_all[seed_idx], pred_labels_all[seed_idx])
        acc = accuracy_score(correct_labels_all[seed_idx], pred_labels_all[seed_idx])
        f1 = f1_score(correct_labels_all[seed_idx], pred_labels_all[seed_idx], average='macro')
        cfm_list.append(cfm)
        acc_list.append(acc)
        f1_list.append(f1)

    # 結果表示
    for i in range(len(cfm_list)):
        print(f'Seed {i}:')
        print(cfm_list[i])
        print(f'Accuracy: {acc_list[i]:.3f}, F1: {f1_list[i]:.3f}')
        print()

    cfm_mean = np.mean(cfm_list, axis=0)
    cfm_std = np.std(cfm_list, axis=0)
    acc_mean = np.mean(acc_list)
    acc_std = np.std(acc_list)
    f1_mean = np.mean(f1_list)
    f1_std = np.std(f1_list)

    print('===== Overall Results =====')
    print('Recall (class-wise):')
    for i in range(NUM_CLASSES):
        print(f'  Class {i} ({subtype_names[i]}): ${cfm_mean[i, i]:.3f}\!\pm\!{cfm_std[i, i]:.3f}$')
    print(f'Accuracy: ${acc_mean:.3f}\!\pm\!{acc_std:.3f}$')
    print(f'F1 (macro): ${f1_mean:.3f}\!\pm\!{f1_std:.3f}$')

    # ========== AUC の計算 ==========
    # 1 vs. Rest 方式でクラスごとの AUC を計算し、シード間平均・標準偏差を求める
    auc_per_seed = []

    for seed_idx in range(len(seeds)):
        y_true = np.array(correct_labels_all[seed_idx])
        y_score = np.array(pred_probs_all[seed_idx])

        auc_classes = []
        for class_i in range(NUM_CLASSES):
            # このクラス vs 他クラス の二値化
            y_true_binary = (y_true == class_i).astype(int)
            # クラス i のスコア (予測確率)
            y_score_class = y_score[:, class_i]
            # AUC を計算
            auc_val = roc_auc_score(y_true_binary, y_score_class)
            auc_classes.append(auc_val)

        auc_per_seed.append(auc_classes)

    auc_per_seed = np.array(auc_per_seed)  # shape: (n_seeds, n_classes)
    auc_mean = np.mean(auc_per_seed, axis=0)
    auc_std = np.std(auc_per_seed, axis=0)

    print('\nClass-wise AUC (1 vs Rest):')
    for i in range(NUM_CLASSES):
        print(f'  Class {i} ({subtype_names[i]}): ${auc_mean[i]:.3f}\!\pm\!{auc_std[i]:.3f}$')

    # 3クラスAUCの平均
    overall_auc_mean = np.mean(auc_mean)
    overall_auc_std = np.std(auc_mean)
    print(f'Overall AUC: ${overall_auc_mean:.3f}\!\pm\!{overall_auc_std:.3f}$')

    # LaTeX形式での出力
    print('\n===== LaTeX Format =====')
    print(
        f'${acc_mean:.3f}\!\pm\!{acc_std:.3f}$ & ${auc_mean[0]:.3f}\!\pm\!{auc_std[0]:.3f}$ & ${auc_mean[1]:.3f}\!\pm\!{auc_std[1]:.3f}$ & ${auc_mean[2]:.3f}\!\pm\!{auc_std[2]:.3f}$ & ${overall_auc_mean:.3f}\!\pm\!{overall_auc_std:.3f}$')


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, choices=['inference', 'evaluate', 'both'],
                        default='both', help='Mode: inference only, evaluate only, or both')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4],
                        help='List of seeds to process')
    parser.add_argument('--model_dir', type=str, default='../trained_models/WEG_MoE',
                        help='Directory containing trained models')
    parser.add_argument('--result_dir', type=str, default='instance_wise_logits',
                        help='Directory to save/load inference results')

    args = parser.parse_args()

    # Configuration
    PATCH_SIZE = 512
    SUBTYPE_NAMES = ['DLBCL', 'FL', 'Reactive']
    CELL_INPUT_DIM = 4
    GIN_HIDDEN_DIM = 64
    NUM_CLASSES = 3
    BATCH_SIZE = 64
    BAG_SIZE = 50
    NUM_WORKERS = 8
    NUM_GIN_LAYERS = 4
    GIN_OUTPUT_DIM = 256
    L = 256
    DROPOUT_RATE = 0.5

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # Inference
    if args.mode in ['inference', 'both']:
        print("Starting inference...")
        for seed in args.seeds:
            print(f'Processing seed: {seed}')

            # Create data loader
            _, val_loader = create_dataloaders(
                batch_size=BATCH_SIZE,
                num_workers=NUM_WORKERS,
                bag_size=BAG_SIZE,
                seed=seed,
                use_all_instance_for_test=True,
                use_only_test=True,
                use_cell_details=True
            )

            # Create model
            model = AdMGILMoEGatingByGraph(
                cell_input_dim=CELL_INPUT_DIM,
                gin_hidden_dim=GIN_HIDDEN_DIM,
                gin_output_dim=GIN_OUTPUT_DIM,
                num_layers=NUM_GIN_LAYERS,
                L=L,
                num_classes=NUM_CLASSES,
                dropout=DROPOUT_RATE,
                warm_start=True,
                seed=seed,
            ).to(device)

            # Load trained model
            model_path = get_model_path(args.model_dir)
            if os.path.exists(model_path):
                model.load_state_dict(torch.load(model_path, map_location=device))
                print(f'Loaded model from {model_path}')
            else:
                print(f'Model not found at {model_path}, skipping seed {seed}')
                continue

            # Run inference
            instance_coord_contribution_dict = inference(model, val_loader, device)

            # Save results
            save_inference_results(instance_coord_contribution_dict, seed, args.result_dir, SUBTYPE_NAMES)

        print("Inference completed.")

    # Evaluation
    if args.mode in ['evaluate', 'both']:
        print("Starting evaluation...")
        if not os.path.exists(args.result_dir):
            print(f"Result directory {args.result_dir} does not exist. Please run inference first.")
            return

        evaluate_results(args.result_dir, SUBTYPE_NAMES, args.seeds)
        print("Evaluation completed.")


if __name__ == '__main__':
    main()
