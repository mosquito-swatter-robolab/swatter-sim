class AntennaSteering:
    def __init__(self, tau=0.10, gain=3.5, limit=1.5):
        self.tau = tau
        self.gain = gain
        self.limit = limit
        self.contrast = 0.0

    def step(self, left, right, gate, dt):
        l = sum(left) / len(left) if left else 0.0
        r = sum(right) / len(right) if right else 0.0
        denom = l + r
        raw = (l - r) / denom if denom > 0.0 else 0.0
        alpha = dt / (self.tau + dt) if (self.tau + dt) > 0.0 else 1.0
        self.contrast += alpha * (raw - self.contrast)
        cmd = max(-self.limit, min(self.limit, self.gain * self.contrast))
        return cmd * gate
