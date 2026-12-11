"""Does the availability-aware item head (--irs_avail concat/only) actually use the
missing-modality flags o_i?  Reads a finished run's checkpoint, no training.

Three checks on the item score y_i (sig = sigmoid(y_i)):
  1. sanity   : sig group means with the real flags (should match the last IRS_sig log line)
  2. weights  : first-layer weights on the flag inputs vs on the content inputs
  3. flip test: score with the real flags vs score with every flag set to "observed"
                (and, for complete items, one modality set to "missing")

Run from the repo root on the machine that holds the checkpoint, e.g.
  python scripts/inspect_irs_avail.py --dataset baby --seed 0 \
      --ckpt_dir checkpoint/baby/deconf-group-l1.0-k10-availconcat-seed0/
"""
import argparse
import os
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import load_multimodal_dataset  # noqa: E402
from models.ItemRS import ItemRS  # noqa: E402


def build_item_head(state, input_size, modalities):
    """Rebuild ItemRS with the sizes / avail_mode implied by the saved weights."""
    emb = state['out.2.weight'].shape[1]
    n_mod = len(modalities)
    mode = 'none'
    if 'out_avail.0.weight' in state:
        mode = 'only' if state['out_avail.0.weight'].shape[1] == n_mod else 'concat'
    model = ItemRS(input_size=input_size, modalities=modalities, embedding_dim=emb, avail_mode=mode)
    model.load_state_dict(state)
    return model.eval(), mode, emb


@torch.no_grad()
def item_logits(model, mode, x, avail):
    y, _ = model.forward_avail(x, avail) if mode != 'none' else model(x)
    return y.squeeze(1)


@torch.no_grad()
def weight_report(model, mode, emb, x, avail, modalities):
    """Size of first-layer weights on each input block, raw and scaled by the input's spread."""
    W = model.out_avail[0].weight                       # [hidden, n_inputs]
    n_mod = len(modalities)
    print("  weights (first layer of the availability head): column L2 norm, and norm x input std")
    if mode == 'concat':
        enc = torch.cat([model.encoder[m + '_enc'](x[i]) for i, m in enumerate(modalities)], 1)
        content_norm = W[:, :emb * n_mod].norm(dim=0)
        content_eff = content_norm * enc.std(dim=0)
        print("    content inputs (%d cols): norm mean=%.4f, norm x std mean=%.4f"
              % (emb * n_mod, content_norm.mean().item(), content_eff.mean().item()))
        flag_cols = W[:, emb * n_mod:]
    else:
        flag_cols = W
    for i, m in enumerate(modalities):
        nrm = flag_cols[:, i].norm().item()
        print("    flag '%s' observed: norm=%.4f, norm x std=%.4f" % (m, nrm, nrm * avail[:, i].std().item()))


def flip_report(model, mode, x, avail, modalities):
    """How much the score moves when the model is told the truth about missing modalities."""
    full = avail.min(dim=1).values == 1
    inc = ~full
    y = item_logits(model, mode, x, avail)
    spread = y.std().item()

    # Incomplete items: real flags vs pretending every modality is observed.
    y_all_obs = item_logits(model, mode, x, torch.ones_like(avail))
    d = (y - y_all_obs)[inc]
    ds = (torch.sigmoid(y) - torch.sigmoid(y_all_obs))[inc]
    print("  flip test, incomplete items (real flags - all flags observed):")
    print("    logit change: mean=%+.4f, std=%.4f, share<0=%.1f%%, |mean| / spread of logits=%.3f"
          % (d.mean().item(), d.std().item(), 100 * (d < 0).float().mean().item(), abs(d.mean().item()) / spread))
    print("    sig change  : mean=%+.5f" % ds.mean().item())

    # Complete items: mark one modality as missing.
    for i, m in enumerate(modalities):
        a = avail.clone()
        a[:, i] = 0
        d = (item_logits(model, mode, x, a) - y)[full]
        print("  flip test, complete items, mark '%s' missing: logit change mean=%+.4f, share<0=%.1f%%"
              % (m, d.mean().item(), 100 * (d < 0).float().mean().item()))

    # Split the complete-vs-incomplete gap into a content part and a flag part.
    s, s_obs = torch.sigmoid(y), torch.sigmoid(y_all_obs)
    gap_real = (s[full].mean() - s[inc].mean()).item()
    gap_content = (s_obs[full].mean() - s_obs[inc].mean()).item()
    print("  sig gap complete - incomplete: total=%+.5f = content part %+.5f + flag part %+.5f"
          % (gap_real, gap_content, gap_real - gap_content))


def report(tag, model, mode, emb, x, avail, modalities):
    full = avail.min(dim=1).values == 1
    y = item_logits(model, mode, x, avail)
    s = torch.sigmoid(y)
    rho = spearmanr(s.cpu().numpy(), avail.sum(dim=1).cpu().numpy()).correlation
    print("\n[%s] avail_mode=%s, %d complete / %d incomplete items" % (tag, mode, full.sum().item(), (~full).sum().item()))
    print("  sig   : complete mean=%.5f median=%.5f | incomplete mean=%.5f median=%.5f"
          % (s[full].mean(), s[full].median(), s[~full].mean(), s[~full].median()))
    print("  logit : complete mean=%.4f | incomplete mean=%.4f | spread (std over items)=%.4f"
          % (y[full].mean(), y[~full].mean(), y.std()))
    print("  Spearman(sig, number of observed modalities) = %+.4f" % rho)
    if mode == 'none':
        print("  (no availability head: weight / flip checks skipped)")
        return
    weight_report(model, mode, emb, x, avail, modalities)
    flip_report(model, mode, x, avail, modalities)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--seed', type=int, required=True, help="seed of the run (fixes the missing-modality mask)")
    p.add_argument('--ckpt_dir', required=True, help="run dir with train_state.pth (and best_rec_model.pth)")
    p.add_argument('--MR', type=float, default=0.4)
    p.add_argument('--complete', default='zero')
    p.add_argument('--dim', type=int, default=128)
    args = p.parse_args()

    # Same loader call as main.py, only to recover the missing mask o_i for this seed.
    _, _, modalities, _, input_size, _, indicator, *_ = load_multimodal_dataset(
        dataset=args.dataset, MR=args.MR, complete=args.complete, seed=args.seed,
        device=torch.device('cpu'), normalize=True, reduced=True, dim=args.dim)
    avail = torch.as_tensor(np.asarray(indicator), dtype=torch.float32)

    # Features the item head sees (completed by diffusion) are only in the rolling state = last epoch.
    last = torch.load(os.path.join(args.ckpt_dir, 'train_state.pth'), map_location='cpu', weights_only=False)
    x = [t.float() for t in last['complete_mm_data']]

    model, mode, emb = build_item_head(last['IRS_model'], input_size, modalities)
    report("last epoch %d" % last['epoch'], model, mode, emb, x, avail, modalities)

    best_path = os.path.join(args.ckpt_dir, 'best_rec_model.pth')
    if os.path.exists(best_path):
        best = torch.load(best_path, map_location='cpu', weights_only=False)
        model, mode, emb = build_item_head(best['IRS_model'], input_size, modalities)
        report("best epoch %d weights, last-epoch features (approx.)" % best['epoch'],
               model, mode, emb, x, avail, modalities)


if __name__ == '__main__':
    main()
