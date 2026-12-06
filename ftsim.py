"""Sensor-fault-tolerant predictive energy management of an LFP battery (peak shaving + TOU).

Plant: 1 MWh LFP BESS (1116 x 280 Ah cells, lumped), 1-RC equivalent circuit, 1-min steps.
Sensors: current (bias, noise), voltage (bias, noise). True capacity may differ from nominal (ageing).
Estimators: standard EKF [SOC, V1]; augmented EKF [SOC, V1, b_I, q=Qnom/Q].
EMS: hourly economic MPC (LP), 24 h horizon, SOC bounds on the estimate (optionally tightened).
"""
import sys, numpy as np, cvxpy as cp
sys.path.insert(0, __import__('os').path.dirname(__file__))
from profiles import make_profiles, P_LIM, P_EXPORT

N_CELL, Q_NOM, V_NOM = 1116, 280.0, 3.2          # cells, Ah, V
E_NOM = N_CELL * Q_NOM * V_NOM / 1000.0           # kWh (~1000)
P_MAX = 500.0                                      # kW
R0, R1, TAU = 0.25e-3, 0.15e-3, 60.0               # ohm, ohm, s
ETA_PCS = 0.975
DT = 60.0                                          # s


def ocv(s):
    s = np.clip(s, 0.0, 1.0)
    return (3.27 + 0.06 * s - 0.35 * np.exp(-s / 0.04) + 0.15 * np.exp((s - 1.0) / 0.03)
            + 0.012 * np.tanh((s - 0.62) / 0.03))


def docv(s, h=1e-4):
    return (ocv(s + h) - ocv(s - h)) / (2 * h)


class Plant:
    def __init__(self, soc0=0.5, cap_ratio=1.0):
        self.s, self.v1, self.Q = soc0, 0.0, Q_NOM * cap_ratio
        self.trip = 0

    def step(self, I):
        """I: cell current, + discharge (A). Returns terminal voltage. Protective cut-off at SOC bounds."""
        if (self.s <= 0.02 and I > 0) or (self.s >= 0.98 and I < 0):
            I = 0.0; self.trip += 1
        a = np.exp(-DT / TAU)
        self.v1 = a * self.v1 + R1 * (1 - a) * I
        self.s -= I * DT / 3600.0 / self.Q
        V = ocv(self.s) - R0 * I - self.v1
        return I, V


class EKF:
    """Standard (aug=False): x=[s, v1]. Augmented (aug=True): x=[s, v1, b, q] with b current bias (A),
    q = Q_nom/Q (inverse relative capacity)."""

    def __init__(self, aug, soc0=0.5, sv=0.005):
        self.aug = aug
        n = 4 if aug else 2
        self.x = np.array([soc0, 0.0, 0.0, 1.0][:n])
        self.P = np.diag([0.05 ** 2, 1e-6, 3.0 ** 2, 0.1 ** 2][:n])
        self.Qw = np.diag([1e-9, 1e-10, 1e-5, 1e-10][:n])
        self.Rv = sv ** 2

    def step(self, Im, Vm):
        a = np.exp(-DT / TAU)
        x = self.x.copy()
        if self.aug:
            s, v1, b, q = x
            Ic = Im - b
            sp = s - Ic * q * DT / 3600.0 / Q_NOM
            v1p = a * v1 + R1 * (1 - a) * Ic
            xp = np.array([sp, v1p, b, q])
            F = np.array([[1, 0, q * DT / 3600 / Q_NOM, -Ic * DT / 3600 / Q_NOM],
                          [0, a, -R1 * (1 - a), 0], [0, 0, 1, 0], [0, 0, 0, 1]])
            Vp = ocv(sp) - R0 * Ic - v1p
            H = np.array([docv(sp), -1.0, R0, 0.0])
        else:
            s, v1 = x
            sp = s - Im * DT / 3600.0 / Q_NOM
            v1p = a * v1 + R1 * (1 - a) * Im
            xp = np.array([sp, v1p])
            F = np.array([[1, 0], [0, a]])
            Vp = ocv(sp) - R0 * Im - v1p
            H = np.array([docv(sp), -1.0])
        Pp = F @ self.P @ F.T + self.Qw
        S = H @ Pp @ H + self.Rv
        K = Pp @ H / S
        r = Vm - Vp
        self.x = xp + K * r
        self.P = (np.eye(len(xp)) - np.outer(K, H)) @ Pp
        self.x[0] = np.clip(self.x[0], 0.0, 1.0)
        if self.aug:
            self.x[3] = np.clip(self.x[3], 0.7, 1.5)
        return r, S


class CUSUM:
    """Two-sided CUSUM on the normalised bias estimate z = b_hat / sigma_b (Page, 1954)."""

    def __init__(self, k=1.0, h=600.0):
        self.k, self.h, self.gp, self.gn, self.alarm_t = k, h, 0.0, 0.0, None

    def step(self, z, t):
        self.gp = max(0.0, self.gp + z - self.k)
        self.gn = max(0.0, self.gn - z - self.k)
        if self.alarm_t is None and max(self.gp, self.gn) > self.h:
            self.alarm_t = t
        return self.alarm_t is not None


class EMS:
    def __init__(self, N=24):
        self.N = N
        n = N
        self.net = cp.Parameter(n); self.price = cp.Parameter(n, nonneg=True)
        self.s0 = cp.Parameter(); self.lb = cp.Parameter(); self.ub = cp.Parameter()
        self.calib = cp.Parameter(n, nonneg=True); self.invE = cp.Parameter(nonneg=True)       # 1 where a calibration excursion is requested
        pc = cp.Variable(n, nonneg=True); pd = cp.Variable(n, nonneg=True)
        gi = cp.Variable(n, nonneg=True); ge = cp.Variable(n, nonneg=True)
        sl = cp.Variable(n, nonneg=True); s = cp.Variable(n + 1); sc = cp.Variable(n, nonneg=True)
        eta = ETA_PCS * 0.985
        cons = [s[0] == self.s0, pc <= P_MAX, pd <= P_MAX,
                s[1:] == s[:-1] + (eta * pc - pd / eta) * self.invE,
                s[1:] >= self.lb, s[1:] <= self.ub,
                gi - ge == self.net + pc - pd + 3.0, gi <= P_LIM + sl, ge <= 2000,
                sc >= cp.multiply(self.calib, 0.95 - s[1:])]
        cost = (cp.sum(cp.multiply(self.price, gi)) - P_EXPORT * cp.sum(ge) + 5.0 * cp.sum(sl)
                + 0.01 * cp.sum(pc + pd) - 0.08 * eta * E_NOM * s[n] + 500.0 * cp.sum(sc))
        self.prob = cp.Problem(cp.Minimize(cost), cons)
        self.pc, self.pd = pc, pd

    def act(self, net, price, s0, lb, ub, calib, E=E_NOM):
        self.invE.value = 1.0 / E
        self.net.value = net; self.price.value = price
        self.s0.value = float(np.clip(s0, 0, 1)); self.lb.value = lb; self.ub.value = ub
        self.calib.value = calib
        self.prob.solve(solver=cp.CLARABEL)
        if self.pc.value is None:
            return 0.0, 0.0
        return float(self.pc.value[0]), float(self.pd.value[0])


def simulate(mode, fault, days=60, start_day=150, seed=0, kback=2.0, verbose=False, win=(0.05, 0.95)):
    """mode: 'oracle' | 'std' | 'aug' | 'ft' ;
    fault: dict(bI=final current bias as fraction of 1C, ramp_days, onset_day, bV=voltage bias V, cap=capacity ratio)."""
    rng = np.random.default_rng(seed)
    label = mode; cal_on = mode != 'ftnc'
    if mode == 'ftnc':
        mode = 'ft'
    prof = make_profiles('hot', seed=1)
    plant = Plant(soc0=0.5, cap_ratio=fault.get('cap', 1.0))
    ekf = EKF(aug=(mode in ('aug', 'ft')))
    cus = CUSUM()
    ems = EMS()
    H = days * 24
    sigI, sigV = 0.5, 0.005           # A, V per cell (noise)
    log = {k: np.zeros(H * 60) for k in ['s', 'sh', 'sig', 'b', 'bh', 'qh']}
    hl = {k: np.zeros(H) for k in ['grid', 'viol', 'cost', 'pc', 'pd', 'trip']}
    alarm_t = None
    ncal = 0
    calib = np.zeros(24)
    for h in range(H):
        k = start_day * 24 + h
        idx = np.arange(k, k + 24) % len(prof['load'])
        net = (prof['load'] - prof['pv'])[idx]; price = prof['price'][idx]
        sh = plant.s if mode == 'oracle' else ekf.x[0]
        sig = 0.0 if mode == 'oracle' else float(np.sqrt(max(ekf.P[0, 0], 0)))
        lb, ub = win
        if mode == 'ft':
            lb, ub = win[0] + kback * sig, win[1] - kback * sig
            if ub - lb < 0.2:
                lb, ub = 0.4, 0.6
            # calibration excursion: if SOC uncertainty is large, ask MPC to reach 95 % at the next cheap night hour
            calib = np.zeros(24)
            if cal_on and sig > 0.04:
                hrs = prof['hour'][idx]
                night = np.where((hrs >= 2) & (hrs <= 5))[0]
                if len(night):
                    calib[night[-1]] = 1.0
                lb, ub = min(lb, win[0] + kback * 0.04), max(ub, 0.95)
        if mode == 'oracle': Eh = E_NOM * fault.get('cap', 1.0)
        elif mode == 'std': Eh = E_NOM
        else: Eh = E_NOM / ekf.x[3]
        ncal += int(calib.sum() > 0)
        pc, pd = ems.act(net, price, sh, lb, ub, calib, Eh)
        Pdc = pd / ETA_PCS - pc * ETA_PCS
        trips0 = plant.trip
        E_ch = E_dis = 0.0
        for m in range(60):
            t = h * 60 + m
            Vcell = ocv(plant.s)
            Icell = Pdc * 1000.0 / N_CELL / Vcell
            Ia, V = plant.step(Icell)
            dfrac = min(1.0, max(0.0, (t / 1440.0 - fault.get('onset_day', 5)) / max(fault.get('ramp_days', 10), 1e-9)))
            bI = fault.get('bI', 0.0) * Q_NOM * dfrac
            bV = fault.get('bV', 0.0) * dfrac
            Im = Ia + bI + rng.normal(0, sigI)
            Vm = V + bV + rng.normal(0, sigV)
            if mode != 'oracle':
                ekf.step(Im, Vm)
            if mode == 'ft':
                # CUSUM on bias estimate in units of 0.1 % C, after a 2-day burn-in
                if t > 2 * 1440 and cus.step(ekf.x[2] / (0.001 * Q_NOM), t) and alarm_t is None:
                    alarm_t = t
            Pa = Ia * Vcell * N_CELL / 1000.0
            if Pa >= 0: E_dis += Pa * ETA_PCS / 60.0
            else: E_ch += -Pa / ETA_PCS / 60.0
            log['s'][t] = plant.s; log['sh'][t] = sh if mode == 'oracle' else ekf.x[0]
            log['sig'][t] = sig; log['b'][t] = bI
            if ekf.aug: log['bh'][t] = ekf.x[2]; log['qh'][t] = ekf.x[3]
        g = (prof['load'] - prof['pv'])[k] + E_ch - E_dis + 3.0
        hl['grid'][h] = g; hl['viol'][h] = max(g - P_LIM, 0)
        hl['cost'][h] = prof['price'][k] * max(g, 0) - P_EXPORT * max(-g, 0)
        hl['pc'][h] = E_ch; hl['pd'][h] = E_dis; hl['trip'][h] = plant.trip - trips0
        if verbose and h % 240 == 0:
            print(mode, h, round(plant.s, 3), round(log['sh'][h * 60], 3), flush=True)
    err = log['sh'] - log['s']
    t0 = int(fault.get('onset_day', 5) * 1440)
    res = dict(mode=label, fault=fault, seed=seed,
               rmse=float(np.sqrt(np.mean(err[t0:] ** 2))), maxerr=float(np.max(np.abs(err[t0:]))),
               s_min=float(log['s'].min()), s_max=float(log['s'].max()),
               trip_min=int(hl['trip'].sum()),
               out_min=int(((log['s'] < win[0]) | (log['s'] > win[1])).sum()),
               win=win,
               viol_kWh=float(hl['viol'].sum()), viol_h=int((hl['viol'] > 1).sum()),
               cost=float(hl['cost'].sum()),
               alarm_day=(alarm_t / 1440.0 if alarm_t is not None else None),
               onset_day=fault.get('onset_day', 5),
               bh_end=float(log['bh'][-1]) / Q_NOM if ekf.aug else None,
               qh_end=float(log['qh'][-1]) if ekf.aug else None, ncal=ncal)
    res['log'] = {k: v[::10].astype(np.float32) for k, v in log.items()}
    res['hl'] = hl
    return res


if __name__ == '__main__':
    import time
    t = time.time()
    r = simulate(sys.argv[1], dict(bI=float(sys.argv[2]), cap=float(sys.argv[3]), onset_day=5, ramp_days=10), days=int(sys.argv[4]))
    print({k: v for k, v in r.items() if k not in ('log', 'hl')}, round(time.time() - t, 1), 's')


FAULTS = {
    'none':        dict(bI=0.0, cap=1.0),
    'bias0.2r':    dict(bI=0.002, cap=1.0, ramp_days=10),
    'bias0.5r':    dict(bI=0.005, cap=1.0, ramp_days=10),
    'bias1.0s':    dict(bI=0.010, cap=1.0, ramp_days=0),
    'age85':       dict(bI=0.0, cap=0.85),
    'bias0.5+age': dict(bI=0.005, cap=0.85, ramp_days=10),
    'vbias3mV':    dict(bI=0.0, bV=0.003, cap=1.0, ramp_days=10),
}
for _f in FAULTS.values():
    _f.setdefault('onset_day', 5); _f.setdefault('ramp_days', 10)


def run_job(j):
    m, fn, s = j
    r = simulate(m, FAULTS[fn], days=60, seed=s)
    r['fname'] = fn
    return r


def run_job_win(j):
    m, fn, s = j
    r = simulate(m, FAULTS[fn], days=60, seed=s, win=(0.2, 0.8))
    r['fname'] = fn + '_win'
    return r


def run_job_flat(j):
    m, fn, s = j
    r = simulate(m, FAULTS[fn], days=60, seed=s, win=(0.2, 0.55))
    r['fname'] = fn + '_flat'
    return r
