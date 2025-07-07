import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import pykt
'''
Implements a RNN with LSTM-cells to perform knowledge tracing
'''
class DKTNet(nn.Module):
    def __init__(self, num_tasks, hidden_size=100):
        super(DKTNet, self).__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(num_tasks * 2, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_tasks)

    def forward(self, x):
        emb = self.embedding(x)
        lstm_out, _ = self.lstm(emb)
        out = self.fc(lstm_out)
        return torch.sigmoid(out)

class DKTModel:
    def __init__(self, num_tasks, model_path="dkt_model.pt"):
        self.model = DKTNet(num_tasks)
        self.model.load_state_dict(torch.load(model_path))
        self.model.eval()
        self.num_tasks = num_tasks

    def predict(self, present: pd.DataFrame) -> pd.DataFrame:
        known = present.values[0]
        seq = []
        for idx, val in enumerate(known):
            if val > 0:
                correctness = 1 if val >= 2.5 else 0
                input_id = idx + (correctness * self.num_tasks)
                seq.append(input_id)

        if not seq:
            # If no known data, return 0.5 everywhere
            return pd.DataFrame(np.full((1, self.num_tasks), 2.5), columns=present.columns)

        seq_tensor = torch.tensor([seq], dtype=torch.long)
        with torch.no_grad():
            preds = self.model(seq_tensor)
        last_pred = preds[0, -1].numpy()  # shape: (num_tasks, )

        scaled_preds = last_pred * 5.0
        pred_df = pd.DataFrame([scaled_preds], columns=present.columns)
        # Zero-out the past:
        pred_df.iloc[0, :len(known)] = 0
        return pred_df