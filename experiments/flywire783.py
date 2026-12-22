import sys
import re
from pathlib import Path

import numpy as np
import pandas as pd
import brian2 as b


class Brain:
    def __init__(self, root, seed, orn_types=("ORN_DM1",)):
        root = Path(root)
        d = root / "reports" / "Drosophila_brain_model-main"
        sys.path.insert(0, str(d))
        import model as upstream
        b.start_scope()
        b.seed(seed)
        b.prefs.codegen.target = "numpy"
        b.defaultclock.dt = .1 * b.ms
        params = dict(upstream.default_params)
        params["eq_rst"] = "v = v_rst; g = 0*mV"
        neu, syn, _ = upstream.create_model(str(d / "Completeness_783.csv"), str(d / "Connectivity_783.parquet"), params)
        root_ids = pd.read_csv(d / "Completeness_783.csv", index_col=0).index.astype(str)
        types = pd.read_csv(root / "reports" / "codex783-types.csv.gz", dtype=str).set_index("root_id")["primary_type"].reindex(root_ids).fillna("")
        sides = pd.read_csv(root / "reports" / "codex783-sides.csv.gz", dtype=str).set_index("root_id")["side"].reindex(root_ids).fillna("")
        orn = types.isin(orn_types).to_numpy()
        pn = (types == "DM1_lPN").to_numpy()
        side = sides.to_numpy()
        L = np.flatnonzero(orn & (side == "left"))
        R = np.flatnonzero(orn & (side == "right"))
        pn_l = np.flatnonzero(pn & (side == "left"))
        pn_r = np.flatnonzero(pn & (side == "right"))
        assert len(neu) == 138639
        for orn_type in orn_types:
            for current_side in ("left", "right"):
                assert np.any((types.to_numpy() == orn_type) & (side == current_side)), (orn_type, current_side)
        if tuple(orn_types) == ("ORN_DM1",):
            assert L.size + R.size == 68
        assert pn_l.size == 1 and pn_r.size == 1
        ORNs = np.r_[L, R]
        self.nL = L.size
        self.orn_l = L.copy()
        self.orn_r = R.copy()
        self.orn_rates = (0.0, 0.0)
        self.pn = np.array([pn_l[0] if pn_l.size else -1, pn_r[0] if pn_r.size else -1], dtype=int)
        self.sides = side
        type_values = types.to_numpy()
        pn_pattern = re.compile(r"^(DM1|DM4|DP1m|DM2|VA2|VM2)_(adPN|lPN|vPN|lvPN|ilPN)$")
        tracked = set(orn_types)
        tracked.update(name for name in ("DNa15", "DNb01") if np.any(type_values == name))
        tracked.update(value for value in type_values if pn_pattern.fullmatch(value))
        self.type_indices = {name: np.flatnonzero(type_values == name) for name in tracked}
        self.inp = b.PoissonGroup(ORNs.size, rates=0 * b.Hz)
        stim = b.Synapses(self.inp, neu, on_pre="v_post += 68.75*mV")
        stim.connect(i=np.arange(ORNs.size), j=ORNs)
        neu.rfc[ORNs] = 0 * b.ms
        self.monitor = b.SpikeMonitor(neu, record=False)
        self.net = b.Network(neu, syn, self.inp, stim, self.monitor)

    def step(self, left_hz, right_hz, ms=10, read_orn=False):
        self.inp.rates[:self.nL] = left_hz * b.Hz
        self.inp.rates[self.nL:] = right_hz * b.Hz
        before_counts = np.asarray(self.monitor.count)
        before = np.array([before_counts[i] if i >= 0 else 0 for i in self.pn])
        if read_orn:
            before_orn = np.asarray(self.monitor.count)[np.r_[self.orn_l, self.orn_r]].copy()
        self.net.run(ms * b.ms, namespace={})
        after_counts = np.asarray(self.monitor.count)
        after = np.array([after_counts[i] if i >= 0 else 0 for i in self.pn])
        if read_orn:
            after_orn = np.asarray(self.monitor.count)[np.r_[self.orn_l, self.orn_r]].copy()
            counts = after_orn - before_orn
            seconds = ms / 1000.0
            self.orn_rates = (float(np.mean(counts[:self.nL]) / seconds),
                              float(np.mean(counts[self.nL:]) / seconds))
        return tuple(map(int, after - before))
