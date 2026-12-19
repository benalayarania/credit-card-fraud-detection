"""Build the summary files for the credit card fraud dashboard.
Input: creditcard.csv (Kaggle "Credit Card Fraud Detection", ULB, Sept 2013, 2 days).
Pure Python (no numpy/pandas). Writes JSON files {rows, meta} into ./out.
Model: logistic regression, standardized features, class-weighted, trained with
mini-batch gradient descent on the first 70% of transactions by time, tested on the last 30%.
Usage: python -I build_data.py <path-to-creditcard.csv> <out-dir>
"""
import csv, json, math, os, random, sys

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
CODE = open(os.path.abspath(__file__), encoding="utf-8").read()
META = [{"label": "build_data.py", "value": CODE, "type": "code", "lang": "python"},
        {"label": "Input", "value": "creditcard.csv (284,807 transactions, 2 days, Sept 2013)"}]

rows = []
with open(src, newline="") as f:
    r = csv.reader(f)
    header = next(r)
    for line in r:
        rows.append([float(x) for x in line[:-1]] + [int(float(line[-1].strip('"')))])
feat = header[1:30]          # V1..V28, Amount
N = len(rows)

def dump(name, data, extra=None):
    with open(os.path.join(out, name), "w", encoding="utf-8") as f:
        json.dump({"rows": data, "meta": META + (extra or [])}, f, separators=(",", ":"))

# 1. summary ----------------------------------------------------------------
fr = [x for x in rows if x[-1] == 1]
lg = [x for x in rows if x[-1] == 0]
amt_f = sum(x[29] for x in fr); amt_l = sum(x[29] for x in lg)
def median(v):
    v = sorted(v); n = len(v); return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2
summary = [{
    "transactions": N, "frauds": len(fr), "legit": len(lg),
    "fraud_rate_pct": round(100 * len(fr) / N, 4),
    "total_amount": round(amt_f + amt_l, 2), "fraud_amount": round(amt_f, 2),
    "fraud_amount_pct": round(100 * amt_f / (amt_f + amt_l), 4),
    "avg_fraud_amount": round(amt_f / len(fr), 2), "avg_legit_amount": round(amt_l / len(lg), 2),
    "median_fraud_amount": round(median([x[29] for x in fr]), 2),
    "median_legit_amount": round(median([x[29] for x in lg]), 2),
    "hours_covered": round(max(x[0] for x in rows) / 3600, 1),
}]

# 2. by hour of observation (0..47) ----------------------------------------
hourly = {}
for x in rows:
    h = int(x[0] // 3600)
    d = hourly.setdefault(h, {"hour": h, "transactions": 0, "frauds": 0, "fraud_amount": 0.0})
    d["transactions"] += 1
    if x[-1]:
        d["frauds"] += 1; d["fraud_amount"] += x[29]
hourly = [dict(v, fraud_amount=round(v["fraud_amount"], 2),
               fraud_rate_pct=round(100 * v["frauds"] / v["transactions"], 4),
               day=1 + v["hour"] // 24, hour_of_day=v["hour"] % 24)
          for _, v in sorted(hourly.items())]

# 3. amount bands -----------------------------------------------------------
bands = [(0, 1, "< 1"), (1, 10, "1–10"), (10, 50, "10–50"), (50, 100, "50–100"),
         (100, 250, "100–250"), (250, 500, "250–500"), (500, 1000, "500–1k"), (1000, 1e12, "1k+")]
amount = []
for lo, hi, lab in bands:
    sel = [x for x in rows if lo <= x[29] < hi]
    f_ = sum(x[-1] for x in sel)
    amount.append({"band": lab, "order": len(amount), "transactions": len(sel), "frauds": f_,
                   "legit": len(sel) - f_, "fraud_rate_pct": round(100 * f_ / len(sel), 4) if sel else 0})

# 4. feature separation (Cohen's d) ----------------------------------------
def ms(v):
    m = sum(v) / len(v); return m, math.sqrt(sum((a - m) ** 2 for a in v) / (len(v) - 1))
features = []
for j, name in enumerate(feat, start=1):
    mf, sf = ms([x[j] for x in fr]); ml, sl = ms([x[j] for x in lg])
    pooled = math.sqrt((sf ** 2 + sl ** 2) / 2)
    features.append({"feature": name, "mean_fraud": round(mf, 4), "mean_legit": round(ml, 4),
                     "cohens_d": round((mf - ml) / pooled, 4), "abs_d": round(abs(mf - ml) / pooled, 4)})
features.sort(key=lambda d: -d["abs_d"])

# 5. distribution of the most separating feature ---------------------------
top = features[0]["feature"]; tj = feat.index(top) + 1
lo, hi, nb = -20.0, 10.0, 30
w = (hi - lo) / nb
hist = [{"bin_start": round(lo + i * w, 2), "bin_end": round(lo + (i + 1) * w, 2), "legit": 0, "fraud": 0} for i in range(nb)]
for x in rows:
    i = min(nb - 1, max(0, int((x[tj] - lo) // w)))
    hist[i]["fraud" if x[-1] else "legit"] += 1
tot_f, tot_l = len(fr), len(lg)
for h in hist:
    h["legit_pct"] = round(100 * h["legit"] / tot_l, 4); h["fraud_pct"] = round(100 * h["fraud"] / tot_f, 4)
    h["feature"] = top

# 6. model ------------------------------------------------------------------
rows.sort(key=lambda x: x[0])
cut = int(N * 0.7)
train, test = rows[:cut], rows[cut:]
def prep(x):
    return [x[j] for j in range(1, 29)] + [math.log1p(x[29])]
Xtr = [prep(x) for x in train]; ytr = [x[-1] for x in train]
P = len(Xtr[0])
mu = [sum(c) / len(Xtr) for c in zip(*Xtr)]
sd = [math.sqrt(sum((a - m) ** 2 for a in c) / len(c)) or 1 for c, m in zip(zip(*Xtr), mu)]
std = lambda v: [(a - m) / s for a, m, s in zip(v, mu, sd)]
Xtr = [std(v) for v in Xtr]
pos = sum(ytr); wpos = (len(ytr) - pos) / pos / 10   # moderate re-weighting of the rare class
random.seed(7)
W = [0.0] * P; b = 0.0; lr = 0.05; lam = 1e-4; B = 512
idx = list(range(len(Xtr)))
sig = lambda z: 1 / (1 + math.exp(-z)) if z > -35 else 0.0
for epoch in range(6):
    random.shuffle(idx)
    for s in range(0, len(idx), B):
        gW = [0.0] * P; gb = 0.0; cw = 0.0
        for i in idx[s:s + B]:
            v = Xtr[i]; y = ytr[i]; wt = wpos if y else 1.0
            e = (sig(b + sum(a * c for a, c in zip(W, v))) - y) * wt
            for k in range(P): gW[k] += e * v[k]
            gb += e; cw += wt
        for k in range(P): W[k] -= lr * (gW[k] / cw + lam * W[k])
        b -= lr * gb / cw
    lr *= 0.7

scores = [(sig(b + sum(a * c for a, c in zip(W, std(prep(x))))), x[-1], x[29]) for x in test]
scores.sort(key=lambda t: -t[0])
TP_all = sum(t[1] for t in scores); NN = len(scores) - TP_all
# ROC / PR
roc, pr = [{"fpr": 0.0, "tpr": 0.0}], []
tp = fp = 0; auc = 0.0; ap = 0.0; prev_fpr = prev_tpr = 0.0; prev_rec = 0.0
for k, (s, y, _) in enumerate(scores):
    if y: tp += 1
    else: fp += 1
    last = k == len(scores) - 1 or scores[k + 1][0] != s
    if last:
        tpr, fpr = tp / TP_all, fp / NN
        auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2
        prec = tp / (tp + fp)
        ap += (tpr - prev_rec) * prec
        roc.append({"fpr": fpr, "tpr": tpr}); pr.append({"recall": tpr, "precision": prec, "threshold": s})
        prev_fpr, prev_tpr, prev_rec = fpr, tpr, tpr
def thin(pts, key, n=120):
    out_, last = [], None
    for p in pts:
        if last is None or abs(p[key] - last) >= 1 / n or p is pts[-1]:
            out_.append(p); last = p[key]
    return out_
roc = [{k: round(v, 5) for k, v in p.items()} for p in thin(roc, "fpr", 400)]
pr = [{k: round(v, 5) for k, v in p.items()} for p in thin(pr, "recall", 200)]

# threshold table
thresholds = []
for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]:
    tp_ = sum(1 for s, y, _ in scores if s >= t and y); fp_ = sum(1 for s, y, _ in scores if s >= t and not y)
    fn_ = TP_all - tp_; tn_ = NN - fp_
    caught = sum(a for s, y, a in scores if s >= t and y); missed = sum(a for s, y, a in scores if s < t and y)
    p_ = tp_ / (tp_ + fp_) if tp_ + fp_ else 0; r_ = tp_ / TP_all
    thresholds.append({"threshold": t, "tp": tp_, "fp": fp_, "fn": fn_, "tn": tn_,
                       "precision": round(p_, 4), "recall": round(r_, 4),
                       "f1": round(2 * p_ * r_ / (p_ + r_), 4) if p_ + r_ else 0,
                       "alerts": tp_ + fp_, "fraud_amount_caught": round(caught, 2),
                       "fraud_amount_missed": round(missed, 2)})
model = [{"model": "Logistic regression (class-weighted)", "train_rows": len(train), "test_rows": len(test),
          "test_frauds": TP_all, "roc_auc": round(auc, 4), "average_precision": round(ap, 4),
          "baseline_precision": round(TP_all / len(test), 5)}]
coef = sorted([{"feature": n, "weight": round(w_, 4)} for n, w_ in zip(feat[:28] + ["log(Amount)"], W)],
              key=lambda d: -abs(d["weight"]))

dump("summary.json", summary)
dump("hourly.json", hourly)
dump("amount_bands.json", amount)
dump("features.json", features)
dump("top_feature_hist.json", hist)
dump("model.json", model)
dump("roc.json", roc)
dump("pr.json", pr)
dump("thresholds.json", thresholds)
dump("coefficients.json", coef)
print(json.dumps(summary), json.dumps(model), features[:5], thresholds[4], sep="\n")
