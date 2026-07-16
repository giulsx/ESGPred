import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report

from config import INV_GRADE_MAP


def evaluate_and_export_errors(model, X_tensor, edge_index, edge_attr, Y_tensor, mask_test, df_info, output_csv: str):
    
    model.eval()
    with torch.no_grad():
        final_out = model(X_tensor, edge_index, edge_attr)
        final_preds = final_out.argmax(dim=1)[mask_test].cpu().numpy()

    y_true = Y_tensor[mask_test].cpu().numpy()
    print(classification_report(y_true, final_preds, target_names=["A", "B", "C", "D"]))

    probs = F.softmax(final_out, dim=1)
    test_indices = np.where(mask_test.cpu().numpy())[0]

    misclassified = []
    for node_idx in test_indices:
        true_idx = Y_tensor[node_idx].item()
        pred_idx = final_out.argmax(dim=1)[node_idx].item()
        if true_idx != pred_idx:
            p = probs[node_idx].cpu().numpy()
            misclassified.append(
                {
                    "Company": df_info.iloc[node_idx]["Company_Name"],
                    "Filename": df_info.iloc[node_idx]["Extracted TXT File"],
                    "Label_Reale": INV_GRADE_MAP[true_idx],
                    "Label_Predetta": INV_GRADE_MAP[pred_idx],
                    "Confidenza_Errore": round(p[pred_idx], 4),
                    "Prob_A": round(p[0], 4),
                    "Prob_B": round(p[1], 4),
                    "Prob_C": round(p[2], 4),
                    "Prob_D": round(p[3], 4),
                }
            )

    if misclassified:
        pd.DataFrame(misclassified).to_csv(output_csv, index=False)
        print(f"Saved file: '{output_csv}' with {len(misclassified)} errors.")
    else:
        print("No classification errors.")

    return misclassified
