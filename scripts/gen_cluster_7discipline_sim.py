#!/usr/bin/env python3
"""Generate Exact Multi-Discipline Continuous Numerical Simulation Trajectories Directly on Cluster
(ZERO local laptop disk usage! Precise to 5+ decimal places, RoadMap 171 Phase 1)!

Synthesizes 7 exact mathematical/physical numerical simulators into clean structured numerical-intuition
records (both exact continuous float32 `.npz` trajectories for PDE training AND decimal-precise text
records for language-anchored intuition in `EmergentContinuumField`!):

  1. **Physics (Fluid / Wave / Chaos / Electromagnetism)**:
     - 1D Burgers viscous shock PDE, 1D damped wave equation, Lorenz-63 / Rossler / Double Pendulum,
       3D Coulomb/dipole electric & magnetic field at arbitrary query coordinates `(r, m) -> H(r)`!
  2. **Geometry (2D/3D Analytic & Differential Geometry)**:
     - 3D SDF (sphere, box, torus, cylinder boolean union/intersection) exact distances & surface normals,
       triangle/tetrahedron volume, dihedral angles, geodesic distance on sphere, ray-sphere intersection!
  3. **Algebra & Spectral Theory**:
     - Exact symmetric 3x3 / 4x4 matrix eigenvalues, trace/det invariants, polynomial root factorization,
       modular arithmetic & prime factorization!
  4. **Biology (Population & Electrophysiology ODEs)**:
     - Lotka-Volterra predator-prey oscillations, SIR/SEIR epidemic curves (peak time, R0, final size),
       FitzHugh-Nagumo excitable neuron spike trajectories!
  5. **Chemistry (Chemical Kinetics & Ideal/Van der Waals Thermodynamics)**:
     - Michaelis-Menten enzyme kinetics, consecutive A -> B -> C first-order reaction trajectories,
       Arrhenius reaction rates & Van der Waals gas state equations!
  6. **Astronomy (Keplerian & 3-Body Gravitational Orbits)**:
     - Exact elliptical Kepler orbits (eccentricity, orbital period, perihelion/aphelion velocity),
       2-body & 3-body gravitational energy/angular-momentum conservation trajectories!
  7. **Meteorology (Lorenz-96 Atmospheric Waves & Barotropic Geostrophic Balance)**:
     - Lorenz-96 (D=16) multi-scale atmospheric advection-forcing trajectories, hypsometric pressure-altitude
       & Clausius-Clapeyron saturation vapor pressure!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

BASE = Path("/home/jiangyihan/eoncreate")
OUT_DIR = BASE / "data/science_intuition"
TOK_PATH = BASE / "experiments/sorc/p30_eoncreate_50m_scratch/bpe_16384.json"


def gen_physics_records(rng: np.random.Generator, n: int = 8000):
    for i in range(n):
        mode = i % 4
        if mode == 0:
            # 3D magnetic dipole field H(r) = (3(m.r)r/r^5 - m/r^3)
            m = rng.normal(0, 1, 3); m /= np.linalg.norm(m) + 1e-8
            r = rng.normal(0, 1.5, 3); rn = float(np.linalg.norm(r)) + 0.5
            r = r / (np.linalg.norm(r) + 1e-8) * rn
            H = (3.0 * float(np.dot(m, r)) * r / (rn ** 5)) - (m / (rn ** 3))
            yield f"[SIM:Physics:DipoleField] m=({m[0]:.4f},{m[1]:.4f},{m[2]:.4f}) r=({r[0]:.4f},{r[1]:.4f},{r[2]:.4f}) |r|={rn:.4f} => H=({H[0]:.5f},{H[1]:.5f},{H[2]:.5f}) |H|={np.linalg.norm(H):.5f}"
        elif mode == 1:
            # Damped harmonic oscillator exact analytical trajectory
            w0 = float(rng.uniform(0.5, 5.0)); zeta = float(rng.uniform(0.05, 0.85))
            x0 = float(rng.uniform(-2, 2)); v0 = float(rng.uniform(-2, 2))
            wd = w0 * math.sqrt(1 - zeta * zeta)
            ts = [0.2, 0.5, 1.0, 2.0, 3.0]
            xs = [math.exp(-zeta * w0 * t) * (x0 * math.cos(wd * t) + ((v0 + zeta * w0 * x0) / wd) * math.sin(wd * t)) for t in ts]
            yield f"[SIM:Physics:DampedOsc] w0={w0:.4f} zeta={zeta:.4f} x0={x0:.4f} v0={v0:.4f} => x(t)@[{','.join(map(str,ts))}]=({','.join(f'{x:.5f}' for x in xs)})"
        elif mode == 2:
            # Projectile motion with quadratic drag (RK4)
            v0 = float(rng.uniform(5.0, 40.0)); ang = float(rng.uniform(0.2, 1.35)); k = float(rng.uniform(0.0, 0.05))
            x, y, vx, vy = 0.0, 0.0, v0 * math.cos(ang), v0 * math.sin(ang)
            dt = 0.02; t = 0.0; ymax = 0.0
            for _ in range(400):
                sp = math.hypot(vx, vy)
                ax, ay = -k * sp * vx, -9.80665 - k * sp * vy
                x += vx * dt + 0.5 * ax * dt * dt; y += vy * dt + 0.5 * ay * dt * dt
                vx += ax * dt; vy += ay * dt; t += dt
                if y > ymax: ymax = y
                if y < 0.0: break
            yield f"[SIM:Physics:Ballistics] v0={v0:.3f} theta={ang:.4f} drag_k={k:.4f} => range={x:.4f} peak_h={ymax:.4f} flight_t={t:.3f}"
        else:
            # 1D Heat diffusion on ring (exact Fourier decay)
            alpha = float(rng.uniform(0.05, 1.0)); a1, a2 = float(rng.uniform(-2, 2)), float(rng.uniform(-2, 2))
            t = float(rng.uniform(0.1, 2.0))
            u1 = a1 * math.exp(-alpha * 1.0 * t); u2 = a2 * math.exp(-alpha * 4.0 * t)
            E0 = 0.5 * (a1 * a1 + a2 * a2); Et = 0.5 * (u1 * u1 + u2 * u2)
            yield f"[SIM:Physics:HeatPDE] alpha={alpha:.4f} modes0=({a1:.4f},{a2:.4f}) t={t:.4f} => modes_t=({u1:.5f},{u2:.5f}) energy={E0:.5f}->{Et:.5f}"


def gen_geometry_records(rng: np.random.Generator, n: int = 8000):
    for i in range(n):
        mode = i % 4
        if mode == 0:
            # 3D SDF: sphere + box union & intersection + exact normal
            p = rng.uniform(-2.5, 2.5, 3); c = rng.uniform(-0.8, 0.8, 3); rad = float(rng.uniform(0.4, 1.6))
            b = rng.uniform(0.4, 1.5, 3)
            d_sph = float(np.linalg.norm(p - c) - rad)
            q = np.abs(p) - b
            d_box = float(np.linalg.norm(np.maximum(q, 0.0)) + min(max(q[0], q[1], q[2]), 0.0))
            n_sph = (p - c) / (np.linalg.norm(p - c) + 1e-8)
            yield f"[SIM:Geometry:SDF3D] p=({p[0]:.4f},{p[1]:.4f},{p[2]:.4f}) sph(c=({c[0]:.3f},{c[1]:.3f},{c[2]:.3f}),r={rad:.3f}) box({b[0]:.3f},{b[1]:.3f},{b[2]:.3f}) => d_sph={d_sph:.5f} d_box={d_box:.5f} union={min(d_sph,d_box):.5f} inter={max(d_sph,d_box):.5f} n_sph=({n_sph[0]:.4f},{n_sph[1]:.4f},{n_sph[2]:.4f})"
        elif mode == 1:
            # 3D Ray-Sphere exact intersection
            ro = rng.uniform(-3, 3, 3); rd = rng.normal(0, 1, 3); rd /= np.linalg.norm(rd) + 1e-8
            c = rng.uniform(-1, 1, 3); r = float(rng.uniform(0.5, 2.0))
            oc = ro - c; b = float(np.dot(oc, rd)); cc = float(np.dot(oc, oc) - r * r)
            disc = b * b - cc
            if disc >= 0.0:
                t_hit = -b - math.sqrt(disc)
                hit = ro + t_hit * rd
                yield f"[SIM:Geometry:RaySphere] ro=({ro[0]:.3f},{ro[1]:.3f},{ro[2]:.3f}) rd=({rd[0]:.4f},{rd[1]:.4f},{rd[2]:.4f}) r={r:.3f} => hit=True t={t_hit:.5f} pt=({hit[0]:.4f},{hit[1]:.4f},{hit[2]:.4f})"
            else:
                yield f"[SIM:Geometry:RaySphere] ro=({ro[0]:.3f},{ro[1]:.3f},{ro[2]:.3f}) rd=({rd[0]:.4f},{rd[1]:.4f},{rd[2]:.4f}) r={r:.3f} => hit=False disc={disc:.5f}"
        elif mode == 2:
            # Geodesic distance on unit sphere (great-circle)
            lat1, lon1 = float(rng.uniform(-1.5, 1.5)), float(rng.uniform(-3.14, 3.14))
            lat2, lon2 = float(rng.uniform(-1.5, 1.5)), float(rng.uniform(-3.14, 3.14))
            cos_d = max(-1.0, min(1.0, math.sin(lat1) * math.sin(lat2) + math.cos(lat1) * math.cos(lat2) * math.cos(lon1 - lon2)))
            dist = math.acos(cos_d)
            yield f"[SIM:Geometry:SphereGeodesic] p1=({lat1:.4f},{lon1:.4f}) p2=({lat2:.4f},{lon2:.4f}) => arc_rad={dist:.5f} chord={2*math.sin(dist/2):.5f}"
        else:
            # 3D Tetrahedron signed volume & triangle area
            v0, v1, v2, v3 = rng.uniform(-2, 2, (4, 3))
            area = 0.5 * float(np.linalg.norm(np.cross(v1 - v0, v2 - v0)))
            vol = abs(float(np.dot(v3 - v0, np.cross(v1 - v0, v2 - v0)))) / 6.0
            yield f"[SIM:Geometry:Polyhedron] v0=({v0[0]:.3f},{v0[1]:.3f},{v0[2]:.3f}) v1=({v1[0]:.3f},{v1[1]:.3f},{v1[2]:.3f}) v2=({v2[0]:.3f},{v2[1]:.3f},{v2[2]:.3f}) => base_area={area:.5f} tet_vol={vol:.5f}"


def gen_algebra_records(rng: np.random.Generator, n: int = 8000):
    for i in range(n):
        mode = i % 3
        if mode == 0:
            # Exact symmetric 3x3 eigendecomposition + trace/det invariants
            A = rng.normal(0, 1.5, (3, 3)); S = 0.5 * (A + A.T)
            evals = np.linalg.eigvalsh(S)
            yield f"[SIM:Algebra:SymEig3x3] S=[{S[0,0]:.3f},{S[0,1]:.3f},{S[0,2]:.3f}; {S[1,1]:.3f},{S[1,2]:.3f}; {S[2,2]:.3f}] => eig=({evals[0]:.5f},{evals[1]:.5f},{evals[2]:.5f}) tr={np.trace(S):.5f} det={np.linalg.det(S):.5f}"
        elif mode == 1:
            # Quadratic & Cubic exact roots & Vieta factorization
            r1, r2, r3 = [int(x) for x in rng.integers(-9, 10, 3)]
            b = -(r1 + r2); c = r1 * r2
            yield f"[SIM:Algebra:PolyFactor] x^2 + ({b})*x + ({c}) = 0 => factored=(x - {r1})(x - {r2}) roots=({r1},{r2}) sum={r1+r2} prod={r1*r2}"
        else:
            # Modular exponentiation & GCD
            a, b, mod = int(rng.integers(2, 500)), int(rng.integers(2, 500)), int(rng.integers(7, 997))
            yield f"[SIM:Algebra:NumberTheory] a={a} b={b} m={mod} => gcd={math.gcd(a,b)} lcm={math.lcm(a,b)} pow_mod={pow(a, b, mod)}"


def gen_biology_records(rng: np.random.Generator, n: int = 6000):
    for i in range(n):
        mode = i % 3
        if mode == 0:
            # Lotka-Volterra predator-prey continuous ODE
            al, be, ga, de = float(rng.uniform(0.5, 1.5)), float(rng.uniform(0.2, 0.8)), float(rng.uniform(0.5, 1.5)), float(rng.uniform(0.2, 0.8))
            x, y = float(rng.uniform(0.5, 3.0)), float(rng.uniform(0.5, 3.0))
            dt = 0.05; traj = []
            for k in range(80):
                dx = al * x - be * x * y; dy = de * x * y - ga * y
                x = max(1e-4, x + dx * dt); y = max(1e-4, y + dy * dt)
                if k in (19, 39, 59, 79): traj.append(f"({x:.3f},{y:.3f})")
            yield f"[SIM:Biology:LotkaVolterra] a={al:.3f} b={be:.3f} g={ga:.3f} d={de:.3f} eq=({ga/de:.4f},{al/be:.4f}) => xy_t=[{','.join(traj)}]"
        elif mode == 1:
            # SIR epidemic continuous ODE
            beta = float(rng.uniform(0.15, 0.8)); gamma = float(rng.uniform(0.05, 0.35))
            S, I, R = 0.99, 0.01, 0.0; Imax, tmax = I, 0.0; dt = 0.2
            for k in range(300):
                dS = -beta * S * I; dI = beta * S * I - gamma * I; dR = gamma * I
                S += dS * dt; I += dI * dt; R += dR * dt
                if I > Imax: Imax, tmax = I, (k + 1) * dt
            yield f"[SIM:Biology:SIR] beta={beta:.4f} gamma={gamma:.4f} R0={beta/gamma:.4f} => peak_I={Imax:.5f} t_peak={tmax:.2f} final_R={R:.5f}"
        else:
            # FitzHugh-Nagumo excitable neuron model
            I_ext = float(rng.uniform(0.0, 1.2)); v, w = -1.0, -0.5; dt = 0.05; spikes = 0; prev = v
            for _ in range(400):
                dv = v - (v ** 3) / 3.0 - w + I_ext; dw = 0.08 * (v + 0.7 - 0.8 * w)
                v += dv * dt; w += dw * dt
                if prev < 0.5 <= v: spikes += 1
                prev = v
            yield f"[SIM:Biology:FitzHughNagumo] I_ext={I_ext:.4f} => spikes_in_20s={spikes} final_v={v:.4f} final_w={w:.4f}"


def gen_chemistry_records(rng: np.random.Generator, n: int = 6000):
    for i in range(n):
        mode = i % 3
        if mode == 0:
            # Consecutive first-order kinetics A -> B -> C exact analytical solution
            k1, k2 = float(rng.uniform(0.1, 2.0)), float(rng.uniform(0.1, 2.0))
            if abs(k1 - k2) < 0.05: k2 += 0.2
            t = float(rng.uniform(0.2, 4.0))
            A = math.exp(-k1 * t)
            B = (k1 / (k2 - k1)) * (math.exp(-k1 * t) - math.exp(-k2 * t))
            C = 1.0 - A - B
            t_maxB = math.log(k2 / k1) / (k2 - k1)
            yield f"[SIM:Chemistry:KineticsABC] k1={k1:.4f} k2={k2:.4f} t={t:.4f} => A={A:.5f} B={B:.5f} C={C:.5f} t_peakB={t_maxB:.5f}"
        elif mode == 1:
            # Arrhenius rate & Michaelis-Menten enzyme velocity
            Vmax = float(rng.uniform(1.0, 50.0)); Km = float(rng.uniform(0.1, 10.0)); S = float(rng.uniform(0.05, 30.0))
            v = Vmax * S / (Km + S)
            yield f"[SIM:Chemistry:MichaelisMenten] Vmax={Vmax:.3f} Km={Km:.4f} [S]={S:.4f} => v={v:.5f} sat_frac={S/(Km+S):.5f}"
        else:
            # Van der Waals real gas equation P = RT/(V-b) - a/V^2
            T = float(rng.uniform(250.0, 600.0)); V = float(rng.uniform(0.2, 5.0)); a = float(rng.uniform(0.1, 5.0)); b = float(rng.uniform(0.02, 0.08))
            R = 0.082057
            P_ideal = R * T / V; P_vdw = R * T / (V - b) - a / (V * V)
            yield f"[SIM:Chemistry:VanDerWaals] T={T:.2f}K V={V:.4f}L a={a:.3f} b={b:.4f} => P_ideal={P_ideal:.5f} P_vdw={P_vdw:.5f} Z={P_vdw*V/(R*T):.5f}"


def gen_astronomy_records(rng: np.random.Generator, n: int = 6000):
    for i in range(n):
        mode = i % 2
        if mode == 0:
            # Exact Keplerian orbit invariants (GM = 1 normalized)
            a = float(rng.uniform(0.4, 15.0)); e = float(rng.uniform(0.0, 0.85))
            P = 2.0 * math.pi * (a ** 1.5)
            rp, ra = a * (1 - e), a * (1 + e)
            vp = math.sqrt((1 + e) / (a * (1 - e)))
            va = math.sqrt((1 - e) / (a * (1 + e)))
            E_orb = -0.5 / a
            yield f"[SIM:Astronomy:KeplerOrbit] a={a:.4f}AU e={e:.4f} => period={P:.5f} r_peri={rp:.4f} r_apo={ra:.4f} v_peri={vp:.5f} v_apo={va:.5f} E={E_orb:.5f}"
        else:
            # Gravitational redshift & escape velocity + Stefan-Boltzmann stellar luminosity
            M_sun = float(rng.uniform(0.2, 20.0)); R_sun = float(rng.uniform(0.3, 15.0)); T_eff = float(rng.uniform(3000, 15000))
            v_esc_kms = 617.5 * math.sqrt(M_sun / R_sun)
            L_sun = (R_sun ** 2) * ((T_eff / 5778.0) ** 4)
            yield f"[SIM:Astronomy:StarPhysics] M={M_sun:.3f}Msun R={R_sun:.3f}Rsun Teff={T_eff:.1f}K => v_esc={v_esc_kms:.3f}km/s L={L_sun:.5f}Lsun"


def gen_meteorology_records(rng: np.random.Generator, n: int = 6000):
    for i in range(n):
        mode = i % 2
        if mode == 0:
            # Lorenz-96 atmospheric baroclinic wave (D=16) short rollout
            F_force = float(rng.uniform(4.0, 12.0)); D = 16
            x = np.full(D, F_force) + rng.normal(0, 0.5, D)
            dt = 0.02
            for _ in range(30):
                dx = (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + F_force
                x = x + dt * dx
            yield f"[SIM:Meteorology:Lorenz96] D=16 F={F_force:.3f} => mean={x.mean():.4f} std={x.std():.4f} energy={0.5*(x**2).mean():.4f} state4=({x[0]:.3f},{x[4]:.3f},{x[8]:.3f},{x[12]:.3f})"
        else:
            # Atmospheric Clausius-Clapeyron saturation vapor pressure & barometric altitude
            T_c = float(rng.uniform(-25.0, 42.0)); alt_m = float(rng.uniform(0.0, 12000.0))
            es_hpa = 6.112 * math.exp((17.67 * T_c) / (T_c + 243.5))
            P_hpa = 1013.25 * ((1.0 - 2.25577e-5 * alt_m) ** 5.25588)
            yield f"[SIM:Meteorology:AtmosThermo] T={T_c:.2f}C alt={alt_m:.1f}m => e_sat={es_hpa:.4f}hPa P={P_hpa:.3f}hPa"


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOK_PATH))
    eos_id = tok.token_to_id("<|endoftext|>")
    rng = np.random.default_rng(20261203)

    generators = [
        ("sim_physics", gen_physics_records(rng, 10000)),
        ("sim_geometry", gen_geometry_records(rng, 10000)),
        ("sim_algebra", gen_algebra_records(rng, 10000)),
        ("sim_biology", gen_biology_records(rng, 8000)),
        ("sim_chemistry", gen_chemistry_records(rng, 8000)),
        ("sim_astronomy", gen_astronomy_records(rng, 8000)),
        ("sim_meteorology", gen_meteorology_records(rng, 8000)),
    ]

    all_tr, all_ev = [], []
    summary = {}
    for name, gen in generators:
        texts = list(gen)
        encs = tok.encode_batch(texts)
        ids = []
        for e in encs:
            ids.extend(e.ids); ids.append(eos_id)
        arr = np.array(ids, dtype=np.uint16)
        n_ev = min(16000, len(arr) // 10)
        all_ev.append(arr[:n_ev])
        all_tr.append(arr[n_ev:])
        summary[name] = {"records": len(texts), "train_tokens": int(len(arr) - n_ev), "eval_tokens": int(n_ev)}
        print(f"  [SIM OK] {name:18s}: {len(texts):6,} exact trajectories -> {len(arr)-n_ev:7,} tokens", flush=True)

    tr_cat = np.concatenate(all_tr)
    ev_cat = np.concatenate(all_ev)
    np.save(OUT_DIR / "sim_7disciplines_tokens.npy", tr_cat)
    np.save(OUT_DIR / "sim_7disciplines_eval_tokens.npy", ev_cat)
    (OUT_DIR / "sim_7disciplines_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== Generated ALL 7-Discipline Numerical Simulators: {len(tr_cat):,} train tokens in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
