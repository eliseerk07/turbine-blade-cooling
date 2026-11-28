import numpy as np

Tg, Tc = 1900.0, 900.0            # K: gas relative to blade, coolant
h_g, h_c = 3000.0, 1500.0         # W/m2K: external, internal
k_tbc, k_bc, k_ni = 1.5, 10.0, 22.0
t_bc, t_ni = 100e-6, 1.0e-3       # m

def solve(t_tbc, eta_film, n=400):
    Taw = Tg - eta_film * (Tg - Tc)       # film-cooled adiabatic wall temperature
    layers = [(t, k, nm) for t, k, nm in [(t_tbc, k_tbc, "TBC"), (t_bc, k_bc, "Bond coat"),
              (t_ni, k_ni, "Superalloy")] if t > 0]
    cells = []
    for t, k, _ in layers:
        m = max(4, int(n * t / sum(L[0] for L in layers)))
        cells += [(k, t / m)] * m
    N = len(cells)
    A, b = np.zeros((N, N)), np.zeros(N)
    for i, (k, dx) in enumerate(cells):
        Rw = 1 / h_g + dx / 2 / k if i == 0 else cells[i-1][1] / 2 / cells[i-1][0] + dx / 2 / k
        Re = 1 / h_c + dx / 2 / k if i == N - 1 else dx / 2 / k + cells[i+1][1] / 2 / cells[i+1][0]
        A[i, i] = 1 / Rw + 1 / Re
        if i == 0: b[i] += Taw / Rw
        else: A[i, i - 1] = -1 / Rw
        if i == N - 1: b[i] += Tc / Re
        else: A[i, i + 1] = -1 / Re
    T = np.linalg.solve(A, b)
    q = (Taw - Tc) / (1 / h_g + sum(t / k for t, k, _ in layers) + 1 / h_c)
    R_out = 1 / h_g + sum(t / k for t, k, nm in layers if nm != "Superalloy")
    return dict(Taw=Taw, q=q, T_metal=Taw - q * R_out, profile=T)

for t_um in range(0, 501, 50):
    print(t_um, round(solve(t_um * 1e-6, 0.0)["T_metal"]), round(solve(t_um * 1e-6, 0.3)["T_metal"]))
