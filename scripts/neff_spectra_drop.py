"""Build `paper/neff_spectra.npz` for `paper/neff_evolution.py`'s PAGE 2 out of a finished SM battery.

Page 2 is the momentum-resolved twin of page 1's second panel: that one shows how
much energy each species gained by the end of the march, this one shows WHERE in y it sits, and what
a momentum-averaged (T, mu) ansatz makes of the same march. So it needs two arms at the SAME physics
and the same QED order, differing only in `model.neutrino_fd`, plus their seed ensemble -- the
endpoint spectra carry MC noise, and one seed cannot say whether a 0.1% gap is the ansatz or the draw.

Both arms' `endpoint_spectra.npz` report f on the SAME comoving grid: `setpoint_vals` sets
y = z * particle.temperature, and `temperature` is the FIXED boundary T0 = 1 for LearnedParticle and
EquilibriumParticle alike (the learned T lives in `_temperature_per_condition`). So f_true is
literally 1/(exp(y)+1) in both, the arms are comparable point by point, and this script checks that
rather than assuming it.

The two arms usually sit in one battery directory; `--ansatz-run` splits that when they do not, which
is how the mixing pair is built (scan42_b's D_osc is the spectral half, scan42_c's E_osceq the ansatz).
Split that way they can also come from different trees, so the sha check is its own gate with its own
flag rather than one line in the loop over the physics knobs.

An ATAO battery reports the three EIGENSTATES of H_eff, and page 1 draws FLAVOURS. The two are one
linear map apart and it is EXACT at the endpoint -- V has relaxed to the vacuum PMNS there, which
each run confirms in its own telemetry -- so this script rotates, refuses if the logged frame says
otherwise, and writes both bases (`f_*` flavour, `f_*_eigen` as marched, `pmns_sq` the map).

Run:
  venv/bin/python scripts/neff_spectra_drop.py runs/neff_sm_final --spectral C --ansatz B
  venv/bin/python scripts/neff_spectra_drop.py runs/scan42_b --spectral D_osc --ansatz E_osceq \
      --ansatz-run runs/scan42_c --allow-sha-mismatch
  venv/bin/python paper/neff_evolution.py

"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
from omegaconf import OmegaConf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRID_ATOL = 1e-14  # one deterministic validation_grid; a mismatch means mismatched grid_size
EIGEN_SPECIES = ["nu_1", "nu_2", "nu_3"]
FLAVOUR_SPECIES = ["nu_e", "nu_mu", "nu_tau"]
# |V_ai|^2 at the endpoint has to BE the vacuum |U_ai|^2 for the rotation below to be exact; the
# march logs the frame it actually ended in as step/transfer_ee, so that is checked, not assumed
VACUUM_ATOL = 1e-8


def _pmns_sq():
    """(3, 3) P[a, i] = |U_ai|^2, columns ASCENDING in eigenvalue -- the same ordering convention
    `atao.MatterFrame.vacuum_frame` uses, so eigenstate i here is the run's species i."""
    import torch

    import experiments.neff.mixing as mx

    _, U = torch.linalg.eigh(mx.vacuum_matrix(dtype=torch.float64))
    return U.square().numpy()


def _arm(run_dir, prefix):
    """One arm's seed ensemble: f per species per seed, plus the meters that identify the physics."""
    runs = sorted(glob.glob(os.path.join(run_dir, f"{prefix}_s*")))
    if not runs:
        raise SystemExit(f"no {prefix}_s* under {run_dir}")
    z, f, meta = None, [], []
    for r in runs:
        name = os.path.basename(r)
        spec = np.load(os.path.join(r, "plots_0", "endpoint_spectra.npz"))
        tel = np.load(os.path.join(r, "plots_0", "telemetry.npz"))
        march = np.load(os.path.join(run_dir, "npz", f"{name}.npz"), allow_pickle=True)
        m = json.loads(str(march["meta"]))
        cfg = OmegaConf.load(os.path.join(r, "config_0.yaml"))
        if m["march_incomplete"]:
            raise SystemExit(f"{name}: march_incomplete -- the endpoint is not the endpoint")
        if z is None:
            z = spec["z"]
        elif not np.allclose(spec["z"], z, rtol=0.0, atol=GRID_ATOL):
            raise SystemExit(f"{name}: validation grid differs from {os.path.basename(runs[0])}")
        n_species = len(m["species"])
        f.append([spec[f"f_learned_{i}"] for i in range(n_species)])
        meta.append(
            dict(
                run_name=name,
                seed=m["seed"],
                sha=m["beans_git_sha"],
                neff=m["neff_final"],
                qed_order=m["qed_order"],
                qed_damp_constants=m.get("qed_damp_constants"),  # None: pre-09-14, or kept
                thermal_mass=m.get("thermal_mass"),  # None: an npz older than the key
                neutrino_fd=bool(cfg.model.neutrino_fd),
                species=m["species"],
                logx_max=m["logx_max"],
                processes=m["processes"],
                e_over_e0=[float(spec[f"e_over_e0_{i}"]) for i in range(n_species)],
                n_over_n0=[float(spec[f"n_over_n0_{i}"]) for i in range(n_species)],
                transfer_ee_end=(
                    float(tel["step/transfer_ee"][-1]) if "step/transfer_ee" in tel.files else None
                ),
            )
        )
    # every knob that would make the seeds a different experiment rather than a different draw
    keys = (
        "sha",
        "qed_order",
        "qed_damp_constants",
        "thermal_mass",
        "neutrino_fd",
        "species",
        "logx_max",
    )
    for key in (*keys, "processes"):
        if len({json.dumps(m[key]) for m in meta}) != 1:
            raise SystemExit(f"{prefix}: seeds disagree on {key}: {[m[key] for m in meta]}")
    return z, np.array(f), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="battery directory, e.g. runs/neff_sm_final")
    ap.add_argument("--spectral", default="C", help="arm prefix marching the full spectrum")
    ap.add_argument("--ansatz", default="B", help="arm prefix marching the (T, mu) equilibrium")
    ap.add_argument(
        "--ansatz-run",
        default=None,
        help="battery directory of the ansatz arm when it is not `run_dir` -- the mixing pair is "
        "split across two (runs/scan42_b D_osc spectral, runs/scan42_c E_osceq ansatz)",
    )
    ap.add_argument(
        "--allow-sha-mismatch",
        action="store_true",
        help="accept a pair whose two arms ran from different trees. Only for a difference you "
        "have READ and found inert: unzip both source.zip and diff them, the sha alone proves "
        "nothing (both ends are `-dirty`, and a squash merge renames an identical tree).",
    )
    ap.add_argument(
        "--out", default=os.path.join(REPO, "paper", "neff_evolution", "neff_spectra.npz")
    )
    args = ap.parse_args()

    ansatz_run = args.ansatz_run or args.run_dir
    z, f_s, m_s = _arm(args.run_dir, args.spectral)
    z2, f_a, m_a = _arm(ansatz_run, args.ansatz)
    if not np.allclose(z, z2, rtol=0.0, atol=GRID_ATOL):
        raise SystemExit("the two arms do not share a validation grid")
    # the figure's whole claim is "same march, one ansatz apart", so anything else differing is fatal
    if m_s[0]["neutrino_fd"] or not m_a[0]["neutrino_fd"]:
        raise SystemExit(
            f"--spectral must be neutrino_fd=false and --ansatz true, got "
            f"{m_s[0]['neutrino_fd']} / {m_a[0]['neutrino_fd']}"
        )
    for key in (
        "qed_order",
        "qed_damp_constants",
        "thermal_mass",
        "species",
        "logx_max",
        "processes",
    ):
        if json.dumps(m_s[0][key]) != json.dumps(m_a[0][key]):
            raise SystemExit(f"arms disagree on {key}: {m_s[0][key]} vs {m_a[0][key]}")
    # The sha is the one difference that can be legitimate and still needs an argument: the pair is
    # a DIFFERENCE, so anything that moved between the two trees lands in it. It is a separate gate
    # because a `-dirty` sha names no tree -- source.zip is the record of what actually ran.
    if m_s[0]["sha"] != m_a[0]["sha"] and not args.allow_sha_mismatch:
        raise SystemExit(
            f"arms ran from different trees: {m_s[0]['sha']} (spectral) vs {m_a[0]['sha']} "
            "(ansatz). Diff the two source.zip before deciding; pass --allow-sha-mismatch once "
            "you have, and say why in the drop's provenance note."
        )
    if f_s.shape != f_a.shape:
        raise SystemExit(f"arm shapes differ: {f_s.shape} vs {f_a.shape}")

    # ATAO marches the three EIGENSTATES of H_eff, so both arms report nu_1/nu_2/nu_3 -- but page 1
    # draws FLAVOURS, and a flavour spectrum is what the literature quotes and what BBN reads. The
    # two are one linear map apart, F_a(y) = sum_i |V_ai|^2 f_i(y), and at the endpoint V IS the
    # vacuum U: the matter term dies with the electrons (x_end ~ 148, so e^-148), which the march
    # confirms by logging transfer_ee = sum_i |V_ei|^2 |U_ei|^2 = 0.5499821 = sum_i |U_ei|^4. So the
    # rotation is exact here and nowhere else in the march; it is done at build time, checked
    # against each seed's own logged frame, and BOTH bases go in the npz.
    species, eigen_species, pmns = m_s[0]["species"], None, None
    if species == EIGEN_SPECIES:
        pmns = _pmns_sq()
        vac_ee = float((pmns * pmns).sum(axis=1)[0])
        for m in m_s + m_a:
            got = m["transfer_ee_end"]
            if got is None:
                raise SystemExit(
                    f"{m['run_name']}: no step/transfer_ee -- cannot show the endpoint frame is "
                    "vacuum, so the flavour rotation cannot be justified"
                )
            if abs(got - vac_ee) > VACUUM_ATOL:
                raise SystemExit(
                    f"{m['run_name']}: endpoint transfer_ee={got:.9f} but vacuum is "
                    f"{vac_ee:.9f} -- the frame has NOT relaxed, a constant-PMNS rotation would "
                    "be wrong. Extend the march or rotate with the run's own V(x_end, y)."
                )
        f_s_eigen, f_a_eigen = f_s, f_a
        f_s, f_a = (np.einsum("ai,sit->sat", pmns, f) for f in (f_s_eigen, f_a_eigen))
        # e/e0 and n/n0 divide by the SAME massless boundary for all three, so they are linear in f
        # and rotate with it; the eigenstate values stay in the meta under their own names
        for ms in (m_s, m_a):
            for m in ms:
                for key in ("e_over_e0", "n_over_n0"):
                    m[f"{key}_eigen"] = m[key]
                    m[key] = list(pmns @ np.array(m[key]))
        species, eigen_species = FLAVOUR_SPECIES, EIGEN_SPECIES

    meta = dict(
        source=f"beans {os.path.relpath(args.run_dir, REPO)}, arms {args.spectral}/{args.ansatz}"
        + (
            ""
            if ansatz_run == args.run_dir
            else f" (ansatz from {os.path.relpath(ansatz_run, REPO)})"
        ),
        beans_git_sha=m_s[0]["sha"],
        beans_git_sha_ansatz=m_a[0]["sha"],
        species=species,
        eigen_species=eigen_species,
        qed_order=m_s[0]["qed_order"],
        logx_max=m_s[0]["logx_max"],
        processes=m_s[0]["processes"],
        spectral=[{k: v for k, v in m.items() if k != "species"} for m in m_s],
        ansatz=[{k: v for k, v in m.items() if k != "species"} for m in m_a],
    )
    extra = (
        {}
        if pmns is None
        else dict(f_spectral_eigen=f_s_eigen, f_ansatz_eigen=f_a_eigen, pmns_sq=pmns)
    )
    np.savez(
        args.out,
        y=z,  # = comoving momentum: setpoint_vals' z * T0 with T0 = 1
        f_spectral=f_s,  # (seeds, species, y) -- FLAVOUR when the arms marched eigenstates
        f_ansatz=f_a,
        **extra,
        f_equilibrium=1.0
        / (np.exp(z) + 1.0),  # the frozen (T0, mu=0) boundary the ratios divide by
        meta=json.dumps(meta),
    )
    print(f"wrote {args.out}")
    print(
        f"  {f_s.shape[0]} seeds x {f_s.shape[1]} species x {f_s.shape[2]} y, sha "
        + (
            meta["beans_git_sha"]
            if meta["beans_git_sha"] == meta["beans_git_sha_ansatz"]
            else f"{meta['beans_git_sha']} (spectral) / {meta['beans_git_sha_ansatz']} (ansatz)"
        )
    )
    if pmns is not None:
        print(f"  rotated {EIGEN_SPECIES} -> {FLAVOUR_SPECIES} with the vacuum PMNS (both kept)")
    for tag, ms in (("spectral", m_s), ("ansatz", m_a)):
        neff = np.array([m["neff"] for m in ms])
        sd = f" +/- {neff.std(ddof=1):.6f}" if len(neff) > 1 else ""
        print(f"  {tag:<9} {[m['run_name'] for m in ms]}  N_eff {neff.mean():.6f}{sd}")


if __name__ == "__main__":
    main()
