import numpy as np
import brian2 as b


class Recorder:
    def __init__(self, brain, indices, block):
        self.brain = brain
        self.indices = np.asarray(indices, dtype=int)
        self.neu = brain.monitor.source
        self.syn = brain.net['default_synapses']
        i = np.asarray(self.syn.i[:])
        j = np.asarray(self.syn.j[:])
        w = np.asarray(self.syn.w[:] / b.mV)
        edge, pre, slot, pos, neg = [], [], [], [], []
        for k, n in enumerate(self.indices):
            for e in np.flatnonzero(j == n):
                if w[e] == 0:
                    continue
                edge.append(int(e))
                pre.append(int(i[e]))
                slot.append(k)
                pos.append(max(w[e], 0.0))
                neg.append(min(w[e], 0.0))
        self.edge_idx = np.asarray(edge, dtype=int)
        self.pos = np.asarray(pos, dtype=float)
        self.neg = np.asarray(neg, dtype=float)
        if block and self.edge_idx.size:
            self.syn.w[self.edge_idx[self.neg < 0]] = 0 * b.mV
        self.meter = b.NeuronGroup(2, 'exc : volt\ninh : volt', name='drive_meter')
        self.mirror = b.Synapses(
            self.neu, self.meter, 'pos : volt\nneg : volt',
            on_pre='exc_post += pos\ninh_post += neg',
            delay=1.8 * b.ms, name='drive_mirror')
        self.mirror.connect(i=np.asarray(pre, dtype=int), j=np.asarray(slot, dtype=int))
        self.mirror.pos = self.pos * b.mV
        self.mirror.neg = (0 if block else self.neg) * b.mV
        self.vm = b.StateMonitor(self.neu, ['v', 'g'], record=self.indices,
                                 when='after_synapses', name='rec_vm')
        self.dm = b.StateMonitor(self.meter, ['exc', 'inh'], record=True,
                                 when='after_synapses', name='rec_drive')
        brain.net.add(self.meter, self.mirror, self.vm, self.dm)

    def save(self, path):
        exc = np.asarray(self.dm.exc[:] / b.mV).T
        inh = np.asarray(self.dm.inh[:] / b.mV).T
        zero = np.zeros((1, 2))
        np.savez_compressed(
            path,
            t_s=np.asarray(self.vm.t / b.second),
            v_mv=np.asarray(self.vm.v[:] / b.mV).T,
            g_mv=np.asarray(self.vm.g[:] / b.mV).T,
            e_mv=np.diff(exc, axis=0, prepend=zero),
            i_mv=np.diff(inh, axis=0, prepend=zero),
        )
