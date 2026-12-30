"""How does the amount M2 subtracts split between complete and incomplete items?

Reads finished M2 runs (debias_mode=subtract, gamma_mode=group); no training, CPU only.
For each seed it rebuilds the state of the LAST epoch from train_state.pth (weights,
completed features and modality graphs are all saved there, consistently), recomputes
the group margins the way main.py does at the start of an epoch, and reports:

  A. where the margin is non-zero (each group's top-K items): share of incomplete items
  B. the amount subtracted, summed over every test user and item: share that falls on
     incomplete items, and the mean per pair, split into margin and item-branch score
  C. the ranking itself: Recall@20 and the share of incomplete items in the top 20,
     with the correction and without it (matching score only)

best_rec_model.pth is not used: it lacks the features and graphs of its epoch.

Run from the repo root, e.g.
  python scripts/measure_deduction_split.py --dataset baby --seeds 0 1 2
"""
import argparse
import glob
import json
import os
import pickle
import re
import sys
import warnings

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.cluster import KMeans

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import load_multimodal_dataset  # noqa: E402
from models.ItemRS import ItemRS  # noqa: E402
from models.MRS import MRS  # noqa: E402
from utils.MRS_data import MRS_Data  # noqa: E402

# Model settings of the M2 runs (jobs/deconf-group/*.slurm, else parser.py defaults).
CFG = {
    'baby':       dict(emb=256, H=8, eta=0.7, delta=0.4),
    'tiktok':     dict(emb=256, H=4, eta=0.6, delta=0.3),
    'allrecipes': dict(emb=128, H=8, eta=0.3, delta=0.4),
}
WEIGHT_SIZE, LAYERS = [64, 64], 2
GROUP_K, RANK_K, LAMBDA_CF, TOP = 10, 20, 1.0, 20


def norm_rows(csr):
    rowsum = np.power(np.asarray(csr.sum(1)) + 1e-8, -0.5).flatten()
    rowsum[np.isinf(rowsum)] = 0.
    return (sp.diags(rowsum) * csr).tocoo()


def to_sparse(coo):
    idx = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64))
    return torch.sparse_coo_tensor(idx, torch.from_numpy(coo.data).float(), coo.shape).coalesce()


def last_test_line(log_path, epoch_1based):
    """Recall@20 and F_p@20 printed after the given epoch (None if not found)."""
    if not log_path:
        return None
    seen = False
    with open(log_path, errors='ignore') as f:
        for line in f:
            if re.search(r'Epoch %d: train' % epoch_1based, line):
                seen = True
            elif seen and 'Test_@' in line:
                rec = [float(x) for x in re.search(r'Recall=\[([^\]]+)\]', line).group(1).split(',')]
                fp = [float(x) for x in re.search(r'F=\[([^\]]+)\]', line).group(1).split(',')]
                return rec[2], fp[2]
    return None


@torch.no_grad()
def run_seed(ds, seed, run_dir, log_path, data_cache):
    cfg = CFG[ds]
    st = torch.load(os.path.join(run_dir, 'train_state.pth'), map_location='cpu', weights_only=False)
    best_epoch = None
    bp = os.path.join(run_dir, 'best_rec_model.pth')
    if os.path.exists(bp):
        best_epoch = torch.load(bp, map_location='cpu', weights_only=False)['epoch'] + 1

    _, _, modalities, _, input_size, _, indicator, *_ = load_multimodal_dataset(
        dataset=ds, MR=0.4, complete='zero', seed=seed, device=torch.device('cpu'),
        normalize=True, reduced=True, dim=128)
    avail = np.asarray(indicator)
    incomplete = avail.min(axis=1) == 0                       # item lacks at least one modality

    ui_g, iu_g, mrs_data = data_cache
    n_users, n_items = ui_g.shape
    emb = st['MRS_model']['user_id_embedding.weight'].shape[1]
    assert emb == cfg['emb'], (emb, cfg)

    mrs = MRS(n_users=n_users, n_items=n_items, embedding_dim=emb, weight_size=WEIGHT_SIZE,
              head_num=cfg['H'], isSparse=True, layers=LAYERS, model_cat_rate=cfg['delta'],
              id_cat_rate=cfg['eta'], modalities=modalities, input_size=input_size)
    mrs.load_state_dict(st['MRS_model'])
    mrs.eval()
    irs = ItemRS(input_size=input_size, modalities=modalities, embedding_dim=emb, avail_mode='none')
    irs.load_state_dict(st['IRS_model'])
    irs.eval()

    feats = [t.float() for t in st['complete_mm_data']]
    mm_ui = [t.float().coalesce() for t in st['mm_ui_graph']]
    mm_iu = [t.float().coalesce() for t in st['mm_iu_graph']]
    ua, ia, *_ = mrs(ui_g, iu_g, mm_ui, mm_iu, feats)
    sig = irs(feats)[1].squeeze(1).numpy()
    ua, ia = ua.numpy(), ia.numpy()

    # Group margins, as in Trainer._update_group_margins.
    labels = KMeans(n_clusters=GROUP_K, n_init=10, random_state=seed).fit_predict(ua)
    gs = np.zeros((GROUP_K, n_items), dtype=np.float64)
    for g in range(GROUP_K):
        m = labels == g
        if m.any():
            gs[g] = (ua[m] @ ia.T).mean(axis=0)
    thr = np.partition(gs, -(RANK_K + 1), axis=1)[:, -(RANK_K + 1)]
    margin = np.maximum(0.0, gs - thr[:, None])               # [G, n_items]
    sizes = np.bincount(labels, minlength=GROUP_K).astype(np.float64)

    # A + B: every user, every item (weight each group by its number of users).
    ded = LAMBDA_CF * margin * sig[None, :]                   # amount subtracted per (group, item)
    on = margin > 0
    w_on = (on * sizes[:, None])
    A_share_inc = (w_on[:, incomplete]).sum() / w_on.sum()
    w_ded = ded * sizes[:, None]
    B_share_inc = w_ded[:, incomplete].sum() / w_ded.sum()

    def mean_on(x, mask):
        ww = (w_on * mask[None, :])
        return (x * ww).sum() / ww.sum() if ww.sum() > 0 else float('nan')
    B = dict(ded_c=mean_on(ded, ~incomplete), ded_i=mean_on(ded, incomplete),
             mar_c=mean_on(margin, ~incomplete), mar_i=mean_on(margin, incomplete),
             sig_c=mean_on(np.broadcast_to(sig, margin.shape), ~incomplete),
             sig_i=mean_on(np.broadcast_to(sig, margin.shape), incomplete))

    # C: test ranking with and without the correction.
    test_users = list(mrs_data.test_set.keys())
    pos_len = np.asarray(mrs_data.test_len_list, dtype=np.float64)
    p_inc = incomplete.mean()
    res = {k: [] for k in ('rec_cf', 'rec_raw', 'inc_cf', 'inc_raw', 'fp_cf')}
    for s in range(0, len(test_users), 2048):
        us = test_users[s:s + 2048]
        r = ua[us] @ ia.T
        rows = [(j, it) for j, u in enumerate(us) for it in mrs_data.train_items.get(u, [])]
        for name, rate in (('cf', r - LAMBDA_CF * margin[labels[us]] * sig[None, :]), ('raw', r)):
            rate = rate.astype(np.float64)
            if rows:
                jj, ii = zip(*rows)
                rate[list(jj), list(ii)] = -np.inf
            top = np.argpartition(-rate, TOP, axis=1)[:, :TOP]
            hit = np.array([np.isin(top[j], mrs_data.test_set[u]).sum() for j, u in enumerate(us)])
            inc_frac = incomplete[top].mean(axis=1)
            res['rec_' + name].append(hit / pos_len[s:s + len(us)])
            res['inc_' + name].append(inc_frac)
            if name == 'cf':
                res['fp_cf'].append(1 - np.abs(inc_frac - p_inc) / max(p_inc, 1e-2))
    C = {k: float(np.concatenate(v).mean()) for k, v in res.items()}

    out = dict(dataset=ds, seed=seed, last_epoch=st['epoch'] + 1, best_epoch=best_epoch,
               n_items=int(n_items), p_incomplete=float(p_inc),
               sig_mean_c=float(sig[~incomplete].mean()), sig_mean_i=float(sig[incomplete].mean()),
               A_share_inc_in_group_topk=float(A_share_inc), B_share_inc_of_amount=float(B_share_inc),
               **{k: float(v) for k, v in B.items()}, **C, log_check=last_test_line(log_path, st['epoch'] + 1))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=list(CFG))
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    p.add_argument('--run_root', default='backup/run2/checkpoint/{d}/deconf-group-l1.0-k10-seed{s}')
    p.add_argument('--log_glob', default='backup/run2/logs/deconf-group-{d}-l1.0-k10-seed{s}-*.out')
    p.add_argument('--out', default='')
    args = p.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    ds = args.dataset

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module="scipy.sparse")
        raw = pickle.load(open('./data/%s/train_mat' % ds, 'rb'))
    ui_g, iu_g = to_sparse(norm_rows(raw)), to_sparse(norm_rows(raw.T.tocsr()))
    mrs_data = MRS_Data(path='./data/' + ds, batch_size=2048)

    rows = []
    for s in args.seeds:
        run_dir = args.run_root.format(d=ds, s=s)
        logs = glob.glob(args.log_glob.format(d=ds, s=s))
        out = run_seed(ds, s, run_dir, logs[0] if len(logs) == 1 else None, (ui_g, iu_g, mrs_data))
        print(json.dumps(out), flush=True)
        rows.append(out)
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(rows, f, indent=1)


if __name__ == '__main__':
    main()
