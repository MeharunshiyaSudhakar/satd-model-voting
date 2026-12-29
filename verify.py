"""Recalculate the scores of the paper from the saved predictions.
Usage: git clone https://github.com/gssi/SALA-SATD, then: python verify.py path/to/SALA-SATD
Needs numpy, pandas, scikit-learn. Digits 0-4 = DEFECT, DESIGN, DOCUMENTATION, IMPLEMENTATION, TEST; u = no valid label."""
import sys, re, json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score
H = Path(__file__).parent / 'predictions'; D = Path(sys.argv[1]) / 'RQ3'
L = ['DEFECT', 'DESIGN', 'DOCUMENTATION', 'IMPLEMENTATION', 'TEST']
key = lambda s: re.sub(r'[\W_]+', ' ', str(s).lower()).strip()
def load(n):
    d = pd.read_csv(D / f'refactored_{n}.csv'); return d[d.classification.isin(L)].dropna(subset=['commenttext'])
def labels(d): return d.classification.map(L.index).values, (~d.commenttext.map(key).duplicated()).values
P = lambda n: json.loads((H / f'{n}.json').read_text())
dec = lambda t: np.array([int(c) if c.isdigit() else -1 for c in t])
mf = lambda y, p: f1_score(y, p, labels=range(5), average='macro', zero_division=0)
def vote(a, b, c):                       # majority; the first model decides if all three differ
    n = np.stack([(np.stack([a, b, c]) == j).sum(0) for j in range(5)]); return np.where(n.max(0) >= 2, n.argmax(0), a)
def macro(m): return (2 * np.diag(m)[:5] / np.maximum(m[:5].sum(1) + m[:, :5].sum(0), 1)).mean()
def ci(y, p, q, n=10000):
    r = np.random.default_rng(77); p, q = np.where(p < 0, 5, p), np.where(q < 0, 5, q); o = []
    for _ in range(n):
        i = r.integers(0, len(y), len(y)); c = lambda x: np.bincount(y[i] * 6 + x[i], minlength=36).reshape(6, 6); o.append(macro(c(p)) - macro(c(q)))
    return np.percentile(o, [2.5, 97.5])
def show(name, y, p, q=None):
    t = f'{name:34s} accuracy {(p == y).mean():.3f}  Macro-F1 {mf(y, p):.3f}'
    if q is not None: a, b = ci(y, p, q); t += f'  difference {mf(y, p) - mf(y, q):+.3f} ({a:.3f} to {b:.3f})'
    print(t)
tr, te = load('train'), load('test'); y, f = labels(pd.concat([tr, te], ignore_index=True)); y = y[f]
C, T, A, S, X = P('confirmation'), P('three_copies'), P('cpp_and_ablation'), P('cpp_seeds'), P('exploratory')
for s, n in (('new1', 'main'), ('new2', 'repeat')):
    b, l, r = (dec(C[f'{m}_{s}'])[f] for m in ('sala', 'llm', 'roberta')); v = vote(b, l, r); t = vote(b, dec(T[f'copy2_{s}'])[f], dec(T[f'copy3_{s}'])[f])
    print('---', n); show('base approach', y, b); show('vote - base', y, v, b); show('vote of three copies', y, t); show('vote - three copies', y, v, t)
    if s == 'new1': w = vote(b, dec(A['llm_plain_new1'])[f], dec(A['roberta_plain_new1'])[f]); show('vote with plain voters - base', y, w, b)
print('--- unseen projects (exploratory)'); y0, f0 = labels(tr); b, l, r = (dec(X[f'{m}_proj'])[f0] for m in ('sala', 'llm', 'roberta')); show('base approach', y0[f0], b); show('vote - base', y0[f0], vote(b, l, r), b)
print('--- C++'); yc, b, r = dec(S['y']), dec(A['sala_cpp']), dec(A['roberta_cpp']); show('base approach', yc, b); show('vote, first run - base', yc, vote(b, dec(A['llm_cpp']), r), b)
for s in range(2027, 2032): show(f'vote, seed {s} - base', yc, vote(b, dec(S[f'llm_{s}']), r), b)
