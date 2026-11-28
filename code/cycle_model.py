import numpy as np

# gas properties and fuel
cpa, ga = 1005.0, 1.40        # air
cpg, gg = 1148.0, 4/3         # combustion gas
LHV, R = 43.1e6, 287.0        # J/kg (Jet A), J/kg.K

# cruise: 35,000 ft ISA, Mach 0.85
Ta, pa, M0 = 218.8, 23.84e3, 0.85
V0 = M0 * np.sqrt(ga * R * Ta)

# component efficiencies
eta_intake, eta_fan, eta_comp = 0.98, 0.90, 0.86
eta_b, dp_b = 0.995, 0.04
eta_hpt, eta_lpt, eta_m, eta_noz = 0.90, 0.91, 0.99, 0.98
K, BETA_MAX = 0.15, 0.35      # cooling model constant, max cooling fraction

def cooled_cycle(BPR, FPR, OPR, TIT, T_metal=None):
    T02 = Ta * (1 + (ga - 1) / 2 * M0**2)
    p02 = pa * (1 + eta_intake * (ga - 1) / 2 * M0**2) ** (ga / (ga - 1))
    T013 = T02 * (1 + (FPR ** ((ga - 1) / ga) - 1) / eta_fan)
    p013 = p02 * FPR
    T03 = T013 * (1 + ((OPR / FPR) ** ((ga - 1) / ga) - 1) / eta_comp)
    p03 = p02 * OPR
    # cooling air needed: beta = K * eps / (1 - eps)
    if T_metal is None or TIT <= T_metal:
        beta = 0.0
    else:
        eps = (TIT - T_metal) / (TIT - T03)
        beta = K * eps / (1 - eps)
        if beta > BETA_MAX:
            return None
    mg = 1 - beta                                        # air through combustor
    f = (cpg * TIT - cpa * T03) / (eta_b * LHV - cpg * TIT)
    p04 = p03 * (1 - dp_b)
    # HP turbine: only combustor gas does work, but must drive the whole compressor
    dT_hpt = cpa * (T03 - T013) / (eta_m * mg * (1 + f) * cpg)
    base = 1 - dT_hpt / (eta_hpt * TIT)
    if base <= 0:
        return None
    p045 = p04 * base ** (gg / (gg - 1))
    # cooling air re-mixes before the LP turbine
    mtot = mg * (1 + f) + beta
    T045 = (mg * (1 + f) * cpg * (TIT - dT_hpt) + beta * cpa * T03) / (mtot * cpg)
    # LP turbine drives the fan (core + bypass air)
    dT_lpt = (1 + BPR) * cpa * (T013 - T02) / (eta_m * mtot * cpg)
    base = 1 - dT_lpt / (eta_lpt * T045)
    if base <= 0:
        return None
    p05 = p045 * base ** (gg / (gg - 1))
    if p05 <= pa * 1.02:
        return None
    T05 = T045 - dT_lpt
    Vh = np.sqrt(2 * cpg * eta_noz * T05 * (1 - (pa / p05) ** ((gg - 1) / gg)))
    Vc = np.sqrt(2 * cpa * eta_noz * T013 * (1 - (pa / p013) ** ((ga - 1) / ga)))
    F = mtot * Vh + BPR * Vc - (1 + BPR) * V0           # N per kg/s of core air
    if F <= 0:
        return None
    return dict(beta=beta, TSFC=mg * f / F * 1e6, Fs=F / (1 + BPR))

def best_at_fixed_specific_thrust(TIT, T_metal, target=120.0, OPR=45):
    best = None
    for BPR in np.arange(4, 22.01, 0.25):
        for FPR in np.arange(1.25, 2.4, 0.01):
            r = cooled_cycle(BPR, FPR, OPR, TIT, T_metal)
            if r and abs(r["Fs"] - target) < 1.0 and (best is None or r["TSFC"] < best["TSFC"]):
                best = dict(r, BPR=BPR)
    return best

for name, Tm in [("No cooling penalty", None), ("Superalloy + TBC", 1300), ("CMC-level", 1500)]:
    for TIT in range(1500, 2101, 100):
        r = best_at_fixed_specific_thrust(TIT, Tm)
        print(name, TIT, round(r["BPR"], 2), f"{r['beta']:.1%}", round(r["TSFC"], 2))
