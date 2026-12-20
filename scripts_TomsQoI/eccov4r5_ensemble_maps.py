"""
Seed-ensemble LRP (or OI) maps: averages the maps of the same variables over N NetCDF files written by the ECCOv4r5 scripts
(one per seed, same options otherwise), writes the ensemble mean to <out-dir>/ensemble_mean.nc and prints, per variable:

  member_vs_member  mean Pearson over all pairs of members (how much one network's map can be trusted on its own)
  member_vs_rest    mean Pearson of each member with the mean of the other N-1 (leave-one-out)
  half_vs_half      Pearson of the mean of one half of the members with the mean of the other half, averaged over random
                    splits: how reproducible an ensemble mean of N/2 networks is (Spearman-Brown-like; it rises with N)

Writes ensemble_stats.json. No ECCO data is read.

    python scripts_TomsQoI/eccov4r5_ensemble_maps.py --out-dir <dir> --label sst_class_c6 <run1>/LRP_torch/LRP_..._torch.nc ...
"""

import argparse
import itertools
import json
import os
from os.path import join

import numpy as np
import xarray as xr

def pearson(a, b):
    f = np.isfinite(a) & np.isfinite(b)
    if f.sum() < 2 or a[f].std() == 0 or b[f].std() == 0:
        return float('nan')
    return float(np.corrcoef(a[f], b[f])[0, 1])

if __name__ == "__main__":

    p = argparse.ArgumentParser(description = __doc__.split("\n\n")[0])
    p.add_argument("files", nargs = "+")
    p.add_argument("--out-dir", required = True)
    p.add_argument("--label", default = "ensemble")
    p.add_argument("--splits", type = int, default = 20, help = "random half splits for half_vs_half")
    args = p.parse_args()

    dss = [xr.open_dataset(f) for f in args.files]
    names = [n for n in dss[0].data_vars if all(n in d.data_vars for d in dss[1:])]
    n = len(dss)
    print(f"{args.label}: {n} members, {len(names)} common variables", flush = True)
    if n < 2:
        raise SystemExit("need at least 2 members")

    rng = np.random.default_rng(0)
    mean_ds = dss[0][names].copy(deep = True)
    stats = {'label': args.label, 'files': args.files, 'maps': {}}
    for name in names:
        X = np.stack([d[name].values.astype(np.float64).ravel() for d in dss])   # (members, points)
        with np.errstate(invalid = 'ignore'):
            m = np.nanmean(X, axis = 0)
        mm = [pearson(X[i], X[j]) for i, j in itertools.combinations(range(n), 2)]
        rest = [pearson(X[i], np.nanmean(np.delete(X, i, axis = 0), axis = 0)) for i in range(n)]
        hh = []
        if n >= 4:
            for _ in range(args.splits):
                idx = rng.permutation(n); h = n // 2
                hh.append(pearson(np.nanmean(X[idx[:h]], axis = 0), np.nanmean(X[idx[h:2 * h]], axis = 0)))
        s = {'member_vs_member': float(np.nanmean(mm)), 'member_vs_member_min': float(np.nanmin(mm)),
             'member_vs_rest': float(np.nanmean(rest)),
             'half_vs_half': float(np.nanmean(hh)) if hh else float('nan')}
        stats['maps'][name] = s
        print(f"  {name:32s} member-member {s['member_vs_member']:.3f} (min {s['member_vs_member_min']:.3f})  "
              f"member-rest {s['member_vs_rest']:.3f}  half-half {s['half_vs_half']:.3f}", flush = True)
        mean_ds[name].values = m.reshape(dss[0][name].shape).astype(dss[0][name].dtype)

    os.makedirs(args.out_dir, exist_ok = True)
    mean_ds.attrs['ensemble_members'] = ";".join(args.files)
    mean_ds.to_netcdf(join(args.out_dir, 'ensemble_mean.nc'))
    with open(join(args.out_dir, 'ensemble_stats.json'), 'w') as f:
        json.dump(stats, f, indent = 1)
    print("done", flush = True)
