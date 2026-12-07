"""Warm-start checkpoint for a task whose critic gained inputs appended at the end: the source
checkpoint with the critic's first layer padded by zero-weight columns (normalizer mean 0,
var/std 1) and Adam's moments padded with zeros, so the critic starts exactly as before and
ignores the new inputs until it learns them. Everything else is copied.

    uv run python scripts/make_padded_init.py <src.pt> <dst.pt> <new critic input dim>

With `--actor-history OLD NEW --actor-term-dims D1,D2,...` the actor's history also grows from
OLD to NEW control steps (docs/mount_contact_info). The actor input is flattened per term, oldest
step first, so each term block of OLD steps becomes NEW steps with the NEW - OLD new steps in
front. The new columns get zero weights, the normalizer mean and variance of the oldest old step
of the term, and zero Adam moments: the actor gives the same actions as before.

    uv run python scripts/make_padded_init.py <src.pt> <dst.pt> <new critic input dim> \
        --actor-history 5 15 --actor-term-dims 20,20,3,3,20,3

With `--actor-append H MEAN STD` the actor gains one term of H history steps appended at the end
(docs/mount_imu_accel). MEAN and STD are comma lists with one value per term dimension; they set
the normalizer of the new columns, because the normalizer count of a long run is so large that it
no longer moves. The new columns get zero weights and zero Adam moments.

    uv run python scripts/make_padded_init.py <src.pt> <dst.pt> 95 \
        --actor-append 15 0,0,9.8 1,1,1

With `--critic-norm MEAN STD` (comma lists, one value per new critic input) the critic normalizer
of the new inputs gets these values instead of mean 0, variance 1: raw contact parameters (for
example a stiffness of about 6000) would otherwise reach the critic unscaled. With
`--reset-optimizer` the Adam moments and step counts are cleared (docs/mount_hcm_safe).
"""

import sys

import torch

src, dst, n_new = sys.argv[1], sys.argv[2], int(sys.argv[3])
opts = sys.argv[4:]
ck = torch.load(src, map_location="cpu", weights_only=False)
cs = ck["critic_state_dict"]
n_old = cs["mlp.0.weight"].shape[1]
k = n_new - n_old
assert k > 0 or (k == 0 and ("--actor-history" in opts or "--actor-append" in opts)), (n_old, n_new)


def pad(t, value=0.0):
    return torch.cat([t, torch.full((*t.shape[:-1], k), value, dtype=t.dtype)], dim=-1)


for key in list(cs):
    if key in ("mlp.0.weight", "obs_normalizer._mean"):
        cs[key] = pad(cs[key])
    elif key in ("obs_normalizer._var", "obs_normalizer._std"):
        cs[key] = pad(cs[key], 1.0)
n_opt = 0
for state in ck["optimizer_state_dict"]["state"].values():
    for name, t in state.items():
        if torch.is_tensor(t) and t.dim() == 2 and t.shape == (cs["mlp.0.weight"].shape[0], n_old):
            state[name] = pad(t)
            n_opt += 1
print(
    f"critic input {n_old} -> {n_new}; padded critic layer, normalizer and {n_opt} optimizer moments"
)
if "--critic-norm" in opts:
    i = opts.index("--critic-norm")
    mean, std = (torch.tensor([float(v) for v in opts[i + j].split(",")]) for j in (1, 2))
    assert len(mean) == len(std) == k, (len(mean), len(std), k)
    for key, v in (("_mean", mean), ("_var", std**2), ("_std", std)):
        t = cs[f"obs_normalizer.{key}"]
        t[..., n_old:] = v.to(t.dtype)
    print(f"critic normalizer of the {k} new inputs set from --critic-norm")

if "--actor-history" in opts:
    i = opts.index("--actor-history")
    h_old, h_new = int(opts[i + 1]), int(opts[i + 2])
    dims = [int(d) for d in opts[opts.index("--actor-term-dims") + 1].split(",")]
    act = ck["actor_state_dict"]
    a_old = act["mlp.0.weight"].shape[1]
    assert a_old == h_old * sum(dims) and h_new > h_old, (a_old, h_old, h_new, dims)

    def grow(t, new_cols):
        """Rebuild the last dim term by term: `new_cols(old_block, d)` gives the new steps."""
        parts, start = [], 0
        for d in dims:
            block = t[..., start : start + h_old * d]
            parts += [new_cols(block, d), block]
            start += h_old * d
        return torch.cat(parts, dim=-1)

    def zeros(block, d):
        return torch.zeros((*block.shape[:-1], (h_new - h_old) * d), dtype=block.dtype)

    def oldest(block, d):
        return block[..., :d].repeat(*([1] * (block.dim() - 1)), h_new - h_old)

    rows = act["mlp.0.weight"].shape[0]
    for key in list(act):
        if key == "mlp.0.weight":
            act[key] = grow(act[key], zeros)
        elif key in ("obs_normalizer._mean", "obs_normalizer._var", "obs_normalizer._std"):
            act[key] = grow(act[key], oldest)
    n_opt = 0
    for state in ck["optimizer_state_dict"]["state"].values():
        for name, t in state.items():
            if torch.is_tensor(t) and t.dim() == 2 and t.shape == (rows, a_old):
                state[name] = grow(t, zeros)
                n_opt += 1
    print(
        f"actor input {a_old} -> {act['mlp.0.weight'].shape[1]} (history {h_old} -> {h_new}); "
        f"padded actor layer, normalizer and {n_opt} optimizer moments"
    )

if "--actor-append" in opts:
    i = opts.index("--actor-append")
    h = int(opts[i + 1])
    mean, std = (torch.tensor([float(v) for v in opts[i + j].split(",")]) for j in (2, 3))
    act = ck["actor_state_dict"]
    rows, a_old = act["mlp.0.weight"].shape
    n = h * len(mean)
    tail = {
        "mlp.0.weight": torch.zeros(rows, n),
        "obs_normalizer._mean": mean.repeat(h)[None],
        "obs_normalizer._var": (std**2).repeat(h)[None],
        "obs_normalizer._std": std.repeat(h)[None],
    }
    for key, t in tail.items():
        act[key] = torch.cat([act[key], t.to(act[key].dtype)], dim=-1)
    n_opt = 0
    for state in ck["optimizer_state_dict"]["state"].values():
        for name, t in state.items():
            if torch.is_tensor(t) and t.dim() == 2 and t.shape == (rows, a_old):
                state[name] = torch.cat([t, torch.zeros(rows, n, dtype=t.dtype)], dim=-1)
                n_opt += 1
    print(f"actor input {a_old} -> {a_old + n}; appended term with {n_opt} optimizer moments")
if "--reset-optimizer" in opts:
    # Zero moments under the old step count make the first Adam steps of the new columns too
    # large; with that, a padded hs7 copy fell within 1 s (docs/mount_hcm_safe).
    ck["optimizer_state_dict"]["state"] = {}
    print("optimizer moments and step counts cleared (learning rate kept)")
torch.save(ck, dst)
