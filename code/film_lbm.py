import numpy as np

nx, ny, w, x_slot = 440, 100, 8, 60      # grid, slot width, slot position (cells)
U, nu, Pr = 0.05, 0.008, 0.7             # lattice units: Re_w = U*w/nu = 50
tau, tau_s = 3 * nu + 0.5, 3 * (nu / Pr) + 0.5
ang = np.radians(35.0)

c  = np.array([[0,0],[1,0],[0,1],[-1,0],[0,-1],[1,1],[-1,1],[-1,-1],[1,-1]])   # D2Q9 flow
wq = np.array([4/9] + [1/9]*4 + [1/36]*4); opp = [0,3,4,1,2,7,8,5,6]
c5 = np.array([[0,0],[1,0],[0,1],[-1,0],[0,-1]])                              # D2Q5 temperature
w5 = np.array([1/3, 1/6, 1/6, 1/6, 1/6]); opp5 = [0,3,4,1,2]

def feq(rho, ux, uy):
    cu = 3 * (c[:, 0, None, None] * ux + c[:, 1, None, None] * uy)
    return wq[:, None, None] * rho * (1 + cu + 0.5 * cu**2 - 1.5 * (ux**2 + uy**2))

def geq(th, ux, uy):
    cu = 3 * (c5[:, 0, None, None] * ux + c5[:, 1, None, None] * uy)
    return w5[:, None, None] * th * (1 + cu)

def run(M, steps=20000):
    solid = np.zeros((nx, ny), bool); solid[:, 0] = True          # bottom wall
    slot = np.zeros((nx, ny), bool); slot[x_slot:x_slot + w, 0] = True
    solid[slot] = False
    rho, ux, uy = np.ones((nx, ny)), np.full((nx, ny), U), np.zeros((nx, ny))
    f, g = feq(rho, ux, uy), geq(np.zeros((nx, ny)), ux, uy)
    ujx, ujy = M * U * np.cos(ang), M * U * np.sin(ang)          # coolant jet
    for _ in range(steps):
        rho = f.sum(0)
        ux = (f * c[:, 0, None, None]).sum(0) / rho
        uy = (f * c[:, 1, None, None]).sum(0) / rho
        th = g.sum(0)
        ux[0, 1:], uy[0, 1:], rho[0, 1:], th[0, :] = U, 0, rho[1, 1:], 0     # hot inlet
        ux[slot], uy[slot], rho[slot], th[slot] = ujx, ujy, 1.0, 1.0       # cold jet
        fe, ge = feq(rho, ux, uy), geq(th, ux, uy)
        fout, gout = f - (f - fe) / tau, g - (g - ge) / tau_s           # BGK collision
        fout[:, 0, 1:], gout[:, 0, :] = fe[:, 0, 1:], ge[:, 0, :]
        fout[:, slot], gout[:, slot] = fe[:, slot], ge[:, slot]
        for q in range(9): fout[q, solid] = f[opp[q], solid]         # no-slip wall
        for q in range(5): gout[q, solid] = g[opp5[q], solid]        # adiabatic wall
        for q in range(9): f[q] = np.roll(np.roll(fout[q], c[q, 0], 0), c[q, 1], 1)
        for q in range(5): g[q] = np.roll(np.roll(gout[q], c5[q, 0], 0), c5[q, 1], 1)
        f[4, :, -1], f[7, :, -1], f[8, :, -1] = f[2, :, -1], f[6, :, -1], f[5, :, -1]   # free-slip top
        g[4, :, -1] = 0.0
        f[:, -1, :], g[:, -1, :] = f[:, -2, :], g[:, -2, :]          # outflow
    th = g.sum(0)
    xs = np.arange(x_slot + w, nx - 10)
    return (xs - (x_slot + w)) / w, th[xs, 1]                        # x/w, film effectiveness

for M in [0.5, 1.0, 1.5, 2.5]:
    xw, eta = run(M)
    print(M, [round(float(eta[np.argmin(abs(xw - v))]), 3) for v in (2, 10, 20, 40)])
