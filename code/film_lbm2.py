"""Parameterised version of film_lbm.py: grid scale s and injection angle.
Grid scale s multiplies nx, ny, slot width and slot position; viscosity is set so the
slot Reynolds number U*w/nu stays at 50; steps scale with s so the flow-through time matches."""
import numpy as np, json, sys, time
import film_lbm as base

def run(M, s=1.0, angle=35.0, steps=None):
    nx, ny = int(round(440*s)), int(round(100*s))
    w = int(round(8*s)); x_slot = int(round(60*s))
    U = 0.05; nu = U*w/50.0; alpha = nu/0.7
    tau = 3*nu + 0.5; tau_s = 3*alpha + 0.5
    ang = np.radians(angle)
    steps = steps or int(20000*s)
    c, wq, opp, c5, w5, opp5 = base.c, base.wq, base.opp, base.c5, base.w5, base.opp5
    feq, geq = base.feq, base.geq
    solid = np.zeros((nx, ny), bool); solid[:, 0] = True
    slot = np.zeros((nx, ny), bool); slot[x_slot:x_slot+w, 0] = True
    solid[slot] = False
    rho = np.ones((nx, ny)); ux = np.full((nx, ny), U); uy = np.zeros((nx, ny)); ux[:, 0] = 0
    th = np.zeros((nx, ny))
    f = feq(rho, ux, uy); g = geq(th, ux, uy)
    ujx, ujy = M*U*np.cos(ang), M*U*np.sin(ang)
    g4top = geq(np.zeros((1,1)), np.zeros((1,1)), np.zeros((1,1)))[4,0,0]
    for it in range(steps):
        rho = f.sum(0)
        ux = (f*c[:,0,None,None]).sum(0)/rho
        uy = (f*c[:,1,None,None]).sum(0)/rho
        th = g.sum(0)
        ux[0,1:] = U; uy[0,1:] = 0; rho[0,1:] = rho[1,1:]; th[0,:] = 0
        ux[slot] = ujx; uy[slot] = ujy; rho[slot] = 1.0; th[slot] = 1.0
        fe = feq(rho, ux, uy); ge = geq(th, ux, uy)
        fout = f - (f-fe)/tau; gout = g - (g-ge)/tau_s
        fout[:,0,1:] = fe[:,0,1:]; gout[:,0,:] = ge[:,0,:]
        fout[:,slot] = fe[:,slot]; gout[:,slot] = ge[:,slot]
        for q in range(9): fout[q,solid] = f[opp[q],solid]
        for q in range(5): gout[q,solid] = g[opp5[q],solid]
        for q in range(9): f[q] = np.roll(np.roll(fout[q], c[q,0], 0), c[q,1], 1)
        for q in range(5): g[q] = np.roll(np.roll(gout[q], c5[q,0], 0), c5[q,1], 1)
        f[4,:,-1] = f[2,:,-1]; f[7,:,-1] = f[6,:,-1]; f[8,:,-1] = f[5,:,-1]
        g[4,:,-1] = g4top
        f[:,-1,:] = f[:,-2,:]; g[:,-1,:] = g[:,-2,:]
    th = g.sum(0)
    xs = np.arange(x_slot+w, nx-int(10*s))
    return (xs-(x_slot+w))/w, th[xs,1], th, ux, uy

# Validation (Section 6.4): Goldstein (1971) slot correlation at the CFD conditions
def goldstein(x_over_w, M, Re_w=50, Pr=0.7, angle=35):
    Re_c = Re_w * M
    xi = x_over_w / M * Re_c ** -0.25
    beta = 1 + 1.5e-4 * Re_c * np.sin(np.radians(angle))
    return np.minimum(1, 1.9 * Pr ** (2 / 3) / (1 + 0.329 * xi ** 0.8 * beta))

if __name__ == "__main__":
    tag, M, s, a = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    xd, eta, th, ux, uy = run(M, s, a)
    json.dump(dict(tag=tag, M=M, s=s, angle=a, xd=[round(float(v),3) for v in xd],
                   eta=[round(float(v),4) for v in eta]), open(f"film_{tag}.json","w"))
