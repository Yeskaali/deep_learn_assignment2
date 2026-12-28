"""Score new URLs or HDFS log blocks with the saved detectors.

Usage:
    python predict.py INPUT.csv OUTPUT.csv

INPUT.csv must have a column `url` (phishing CNN) or a column `events`
(HDFS LSTM; event IDs separated by spaces or commas, e.g. "E5 E22 E5 E11 E9").
OUTPUT.csv gets the same rows plus `score` (0..1) and `alert` (0/1, score >= validation threshold).
Convention: 1 = phishing / anomaly, 0 = legitimate / normal. URLs are treated as strings only.
"""
import os, re, sys
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')


class CharCNN(nn.Module):
    def __init__(self, V, emb_dim=32, n_filters=128, kernel_size=5, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(V, emb_dim, padding_idx=0)
        self.conv = nn.Conv1d(emb_dim, n_filters, kernel_size=kernel_size)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters, 1)

    def forward(self, x):
        h = torch.relu(self.conv(self.emb(x).transpose(1, 2)))
        return self.fc(self.drop(h.max(dim=2).values)).squeeze(1)


class LogLSTM(nn.Module):
    def __init__(self, E, emb_dim=16, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(E, emb_dim, padding_idx=0)
        self.rnn = nn.LSTM(emb_dim, hidden, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.emb(x), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.rnn(packed)
        return self.fc(h_n[-1]).squeeze(1)


def score_urls(urls):
    ck = torch.load(os.path.join(MODELS, 'cnn.pt'), map_location='cpu')
    vocab, L = ck['vocab'], ck['L']
    model = CharCNN(ck['V']); model.load_state_dict(ck['state_dict']); model.eval()
    X = np.zeros((len(urls), L), dtype=np.int64)
    for i, u in enumerate(urls):
        ids = [vocab.get(c, 1) for c in str(u)[:L]]
        X[i, :len(ids)] = ids
    with torch.no_grad():
        scores = torch.sigmoid(model(torch.from_numpy(X))).numpy()
    return scores, ck['threshold']


def parse_events(s):
    return [e for e in re.split(r'[\s,\[\]\'"]+', str(s)) if e]


def score_events(event_strings):
    ck = torch.load(os.path.join(MODELS, 'rnn.pt'), map_location='cpu')
    vocab, L = ck['vocab'], ck['L']
    model = LogLSTM(ck['E']); model.load_state_dict(ck['state_dict']); model.eval()
    X = np.zeros((len(event_strings), L), dtype=np.int64); lens = np.ones(len(event_strings), dtype=np.int64)
    for i, s in enumerate(event_strings):
        ids = [vocab.get(e, 1) for e in parse_events(s)[:L]]
        X[i, :len(ids)] = ids; lens[i] = max(len(ids), 1)
    with torch.no_grad():
        scores = torch.sigmoid(model(torch.from_numpy(X), torch.from_numpy(lens))).numpy()
    return scores, ck['threshold']


def main(inp, out):
    df = pd.read_csv(inp)
    if 'url' in df.columns:
        scores, thr = score_urls(df['url'].tolist()); kind = 'URL (char-CNN)'
    elif 'events' in df.columns:
        scores, thr = score_events(df['events'].tolist()); kind = 'HDFS events (LSTM)'
    else:
        sys.exit("Input CSV needs a column 'url' or 'events'.")
    df['score'] = np.round(scores, 4)
    df['alert'] = (scores >= thr).astype(int)
    df.to_csv(out, index=False)
    print(f'{kind}: scored {len(df)} rows, threshold {thr:.4f}, alerts {df["alert"].sum()} -> {out}')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
