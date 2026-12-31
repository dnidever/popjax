#!/usr/bin/env python
"""Fit the SMASH Field 55 (LMC periphery) CMD with popjax and compare with thestorm.

Inputs (copies of thestorm's data files):
  SMASH_Field55_stars.fits.gz   observed catalog (apparent G, I and errors)
  CMD_field55.fits.gz           Milky Way foreground model (thestorm's field
                                CMD; magnitudes are apparent - 18.5)

Model, chosen to match thestorm's Field 55 run (data/default.in) where it can:
* MIST v1.2 isochrones through core He burning and the early AGB
  (``mist_v12_eepgrid_hb_d002.npz``), [Fe/H] on MIST's own values;
* the same 26 age bins as thestorm (0.031-13.9 Gyr);
* Kroupa IMF and binary fraction 0.5 with q >= 0.1, held fixed (thestorm's
  mother file: DECam_q01_b05_..._kroupa), or free with --free-imf;
* distance modulus and A_V free (thestorm fixed mu = 18.5 and applied no
  reddening);
* photometric errors from the catalog (log10 sigma vs magnitude, cubic,
  like thestorm's errorcoefs) plus a 0.01 mag floor in quadrature;
* (or, with ``--ast``, completeness and errors from artificial-star tests,
  :class:`popjax.artstars.ArtificialStars`)
* logistic completeness (thestorm's form, alpha = 2.63) with its 50% point
  where the catalog error reaches 0.2 mag.  thestorm's own estimate (LF
  peak = 70% completeness, ``--comp-method lf``) gives g50 = 25.13, which
  agrees, but i50 = 23.05, 1.2 mag brighter than the error-based 24.27:
  in i the LF peak is the stellar luminosity function itself, not
  incompleteness;
* the foreground as a fixed template with a free amplitude: thestorm's
  field CMD (``--foreground field``, optionally cut into pieces), or the
  popjax Milky Way model (``--foreground mw``: thin disk, thick disk and
  halo templates from :mod:`popjax.milkyway`, Juric et al. 2008 structure),
  optionally with a smooth background-galaxy template (``--galaxies``).

Subcommands:
  fit      build the model, fast_fit (surrogate NUTS), write samples and JSON
  compare  popjax vs thestorm SFH / AMR figures and a JSON summary
"""

import argparse
import dataclasses
import json
import os
import time

import numpy as np

THESTORM_AGES_GYR = [0.031, 0.08, 0.2, 0.3, 0.45, 0.7, 1.0, 1.3, 1.6, 1.9, 2.2, 2.6, 3.0, 3.5, 4.0, 4.5, 5.0,
                     5.5, 6.2, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 13.9]


def err_poly(mag, err, norder=3):
    """Cubic fit of log10(err) vs magnitude (median in 0.25-mag bins), as in thestorm.errorcoefs."""
    from scipy.stats import binned_statistic
    gd = np.isfinite(mag) & np.isfinite(err) & (err > 0) & (err < 2) & (mag < 50)
    bins = np.arange(np.min(mag[gd]) + 0.5, np.max(mag[gd]) - 0.5, 0.25)
    med, edges, _ = binned_statistic(mag[gd], np.log10(err[gd]), statistic="median", bins=bins)
    x = 0.5 * (edges[1:] + edges[:-1])
    ok = np.isfinite(med)
    return np.polyfit(x[ok], med[ok], norder), (x[ok].min(), x[ok].max())


def mag50_from_lf(mag, alpha=2.63):
    """50% completeness magnitude from the LF peak (= 70% completeness), as in thestorm.getcompleteness."""
    gd = np.isfinite(mag) & (mag > 0) & (mag < 50)
    bins = np.arange(np.min(mag[gd]) - 1, np.max(mag[gd]) + 1, 0.1)
    h, e = np.histogram(mag[gd], bins=bins)
    x = 0.5 * (e[1:] + e[:-1])
    k = np.exp(-(np.arange(11) - 5) ** 2 / 9.0)
    sm = np.convolve(h, k / k.sum(), mode="same")
    m70 = x[np.argmax(sm)]
    dm = np.arange(-3, 3, 0.001)
    c = 1 / (1 + np.exp(alpha * dm))
    return float(m70 - np.interp(0.7, c[::-1], dm[::-1]))


# A_band / E(B-V) for DECam g and i (Schlafly & Finkbeiner 2011, R_V = 3.1), used by --deredden
R_G, R_I = 3.214, 1.592


def load_obs(fn):
    from astropy.io import fits
    d = fits.open(fn)[1].data
    g, i = np.asarray(d["G"], float), np.asarray(d["I"], float)
    ge, ie = np.asarray(d["GERR"], float), np.asarray(d["IERR"], float)
    ok = np.isfinite(g) & np.isfinite(i) & (g < 50) & (i < 50)
    return dict(g=g[ok], i=i[ok], gerr=ge[ok], ierr=ie[ok], ebv=np.asarray(d["EBV"], float)[ok],
                ra=np.asarray(d["RA"], float)[ok], dec=np.asarray(d["DEC"], float)[ok])


def footprint_area(ra, dec, cell=0.02):
    """Solid angle (deg**2) of a catalog's footprint: the number of occupied cells of ``cell`` deg.

    Cells are square in (RA cos(Dec_0), Dec) about the median position; a
    cell counts if it holds at least one star.  Edge cells count in full,
    which overestimates the area by about ``perimeter * cell / 2``.
    """
    ra0, dec0 = np.median(ra), np.median(dec)
    x = ((ra - ra0 + 180) % 360 - 180) * np.cos(np.radians(dec0))
    k = np.unique(np.stack([np.floor(x / cell), np.floor((dec - dec0) / cell)]).astype(np.int64), axis=1)
    return float(k.shape[1] * cell ** 2)


def mw_templates(a, grid, bct, R, obs):
    """Milky Way foreground templates (thin disk, thick disk, halo) for the field, plus info.

    The line of sight is the catalog's median (RA, Dec), the solid angle its
    footprint (or ``--mw-area``), and the dust A_V ``--mw-av`` (default
    ``--av``) in a layer of scale height ``--mw-hdust``.  The populations use
    the main model's EEP grid, photometry, IMF breaks and binary q range.
    """
    from popjax.milkyway import MilkyWayModel, radec_to_lb
    l, b = radec_to_lb(float(np.median(obs["ra"])), float(np.median(obs["dec"])))
    area = a.mw_area or footprint_area(obs["ra"], obs["dec"])
    av = a.av if a.mw_av is None else a.mw_av
    t0 = time.time()
    galaxy = None
    if getattr(a, "mw_params", None):   # override the JURIC08 defaults: {"thick": {"H": 700.0}, ...}
        import copy
        from popjax.milkyway import JURIC08
        over = json.load(open(a.mw_params)) if os.path.exists(a.mw_params) else json.loads(a.mw_params)
        over = over.get("params", over)
        galaxy = copy.deepcopy(JURIC08)
        for n, kv in over.items():
            galaxy["components"][n].update({k: float(v) for k, v in kv.items()})
    mw = MilkyWayModel(grid, bct, R, float(l), float(b), area, galaxy=galaxy, av=av, h_dust=a.mw_hdust,
                       nfeh=a.mw_nfeh, nsub=2, nq=10, qmin=a.qmin, fb=a.mw_fb, photometry=a.photometry)
    T = mw.templates()
    info = dict(mw_l=float(l), mw_b=float(b), mw_area_deg2=area, mw_av=av, mw_hdust=a.mw_hdust,
                mw_names=mw.names, mw_counts=T.sum((1, 2)).tolist(),
                mw_mass_cone=mw.mass_shell.sum(1).tolist(), mw_rho0=[mw.galaxy["components"][n]["rho0"] for n in mw.names],
                mw_galaxy={n: {k: v for k, v in c.items() if k != "kind"} for n, c in mw.galaxy["components"].items()},
                mw_build_seconds=time.time() - t0)
    np.savez_compressed(os.path.join(a.outdir, "mw_templates.npz"), templates=T, names=np.array(mw.names),
                        shell_dmod=mw.shell_dmod, mass_shell=mw.mass_shell,
                        shell_counts=np.asarray(mw.B.sum((-1, -2)) * mw.density_profile()[:, None, :]))
    return T, info, mw


def setup(a, edges_gyr=None):
    import jax.numpy as jnp
    from astropy.io import fits
    from popjax.bc import BCTable
    from popjax.hess import HessGrid, Response
    from popjax.isogrid import EEPGrid
    from popjax.model import CMDModel

    obs = load_obs(a.obs)
    if getattr(a, "deredden", False):  # remove the field's differential reddening (map EBV per star)
        e0 = float(np.median(obs["ebv"]))
        obs["g"] = obs["g"] - R_G * (obs["ebv"] - e0)
        obs["i"] = obs["i"] - R_I * (obs["ebv"] - e0)
    cg, rg = err_poly(obs["g"], obs["gerr"])
    ci, ri = err_poly(obs["i"], obs["ierr"])
    floor = a.err_floor

    def mk_sigma(c, r):
        def f(m):
            m = np.clip(np.asarray(m, float), r[0], r[1] + 1.0)      # flat beyond the fitted range at the bright end
            return np.sqrt((10 ** np.polyval(c, m)) ** 2 + floor ** 2)
        return f

    if a.comp_method == "lf":       # thestorm's getcompleteness (LF peak = 70%)
        g50, i50 = mag50_from_lf(obs["g"]), mag50_from_lf(obs["i"])
    else:                           # magnitude where the catalog error reaches comp_err (default 0.2 mag, ~5 sigma)
        mm = np.arange(18, 28, 0.001)
        g50 = float(mm[np.argmin(np.abs(10 ** np.polyval(cg, mm) - a.comp_err))])
        i50 = float(mm[np.argmin(np.abs(10 ** np.polyval(ci, mm) - a.comp_err))])
    g50, i50 = g50 + a.comp_shift, i50 + a.comp_shift
    comp = lambda m50: (lambda m: 1.0 / (1.0 + np.exp(a.comp_alpha * (np.asarray(m) - m50))))
    hg = HessGrid(color_range=tuple(a.color_range), dcolor=a.dcolor, mag_range=tuple(a.mag_range), dmag=a.dmag,
                  blue="DECam_g", red="DECam_i", step=a.step, pad=1.0)
    if getattr(a, "ast", None):     # completeness and errors from artificial-star tests
        from popjax.artstars import DEFAULT_SPLIT, ArtificialStars
        cols = dict(zip(("a_in", "b_in", "a_out", "b_out"), a.ast_cols)) if a.ast_cols else {}
        ast = ArtificialStars.read(a.ast, **cols)
        if a.ast_debias or a.ast_scale != 1.0:
            # debias: remove the bright-star median offset (output - input) in each band;
            # scale: shrink (or stretch) every star's deviation about that offset by ast_scale
            ok = ast.recovered & (ast.b_in < 21.0)
            dA, dB = np.median((ast.a_out - ast.a_in)[ok]), np.median((ast.b_out - ast.b_in)[ok])
            keep = 0.0 if a.ast_debias else 1.0
            s = a.ast_scale
            ast = ArtificialStars(ast.a_in, ast.b_in, ast.a_in + keep * dA + s * (ast.a_out - ast.a_in - dA),
                                  ast.b_in + keep * dB + s * (ast.b_out - ast.b_in - dB), recovered=ast.recovered)
        split = DEFAULT_SPLIT if a.ast_split is None else (a.ast_split or None)
        R = Response.from_artificial_stars(hg, ast, split_edges=split, extra_sigma=a.ast_extra_sigma)
        if a.ast_comp_shift != 0.0:   # move the AST completeness in magnitude at fixed color
            from scipy.ndimage import shift as nd_shift
            k = a.ast_comp_shift / hg.step            # comp'(A, B) = comp(A - dm, B - dm)
            R = dataclasses.replace(R, comp=jnp.asarray(nd_shift(np.asarray(R.comp), (k, k), order=1, mode="nearest"),
                                                        R.comp.dtype))
        if a.ast_use != "both":       # hybrids: AST kernels with analytic completeness, or the reverse
            G = Response.gaussian(hg, mk_sigma(cg, rg), mk_sigma(ci, ri), comp_blue=comp(g50), comp_red=comp(i50),
                                  wing_frac=a.wing_frac, wing_scale=a.wing_scale)
            R = dataclasses.replace(R, comp=G.comp) if a.ast_use == "kernels" else dataclasses.replace(G, comp=R.comp)
        else:
            g50 = i50 = None
    else:
        R = Response.gaussian(hg, mk_sigma(cg, rg), mk_sigma(ci, ri), comp_blue=comp(g50), comp_red=comp(i50),
                              wing_frac=a.wing_frac, wing_scale=a.wing_scale)
    data = np.asarray(hg.bin_data(obs["g"], obs["i"]))
    if getattr(a, "mock_hess", None):              # fit a mock Hess diagram instead of the data
        data = np.asarray(np.load(a.mock_hess)["data"], float)
    grid = EEPGrid.load(a.grid)
    bct = BCTable.load(a.bc)
    T, minfo, mw = [], {}, None
    fg = np.zeros(0)
    if getattr(a, "foreground", "field") == "field":
        # foreground template (thestorm's field CMD: absolute = apparent - 18.5)
        f = fits.open(a.field)[1].data
        fg, fi = np.asarray(f["G"], float) + 18.5, np.asarray(f["I"], float) + 18.5
        # optionally split the field into (apparent i) x (g-i) pieces, each with its own amplitude
        ie = [-np.inf] + list(a.field_split_i) + [np.inf]
        ce = [-np.inf] + list(a.field_split_gi) + [np.inf]
        for i0, i1 in zip(ie[:-1], ie[1:]):
            for c0, c1 in zip(ce[:-1], ce[1:]):
                sel = (fi >= i0) & (fi < i1) & (fg - fi >= c0) & (fg - fi < c1)
                if sel.sum() > 0:
                    T.append(CMDModel.template_from_points(R, fg[sel], fi[sel]))
    elif a.foreground == "mw":       # physical Milky Way model (popjax.milkyway)
        os.makedirs(a.outdir, exist_ok=True)
        Tm, minfo, mw = mw_templates(a, grid, bct, R, obs)
        T += list(Tm)
    if getattr(a, "galaxies", False):   # smooth background-galaxy template (popjax.milkyway.galaxy_template)
        from popjax.milkyway import galaxy_template
        T.append(galaxy_template(R, mag_slope=a.gal_slope, color_mean=a.gal_color, color_sigma=a.gal_sigma,
                                 mag_on=a.gal_on))
    T = np.stack(T)
    edges = np.log10(np.array(THESTORM_AGES_GYR if edges_gyr is None else edges_gyr) * 1e9)
    comps = [(float(lo), float(hi), float(fe)) for fe in a.fehs for lo, hi in zip(edges[:-1], edges[1:])]
    t0 = time.time()
    model = CMDModel(grid, bct, R, comps, nsub=a.nsub, nq=a.nq, qmin=a.qmin, templates=T,
                     hb_spread=a.hb_spread, hb_nodes=a.hb_nodes, photometry=a.photometry)
    model.mw = mw                    # the MilkyWayModel (or None), for structural fits (mw_structure.py)
    info = dict(nstars=int(len(obs["g"])), nstars_in_hess=float(data.sum()), g50=g50, i50=i50,
                err_coef_g=cg.tolist(), err_coef_i=ci.tolist(), err_floor=floor, field_stars=int(len(fg)),
                field_in_hess=float(T.sum()), ntemplates=int(len(T)), ebv_median=float(np.median(obs["ebv"])), build_seconds=time.time() - t0,
                hess_shape=list(data.shape), fine_grid=[hg.na, hg.nb], ncomp=len(comps),
                template_counts=T.sum((1, 2)).tolist(), **minfo)
    return model, data, comps, hg, info


def cmd_fit(a):
    import jax
    import jax.numpy as jnp
    from popjax.fit import Posterior, fast_fit

    os.makedirs(a.outdir, exist_ok=True)
    out = os.path.join(a.outdir, "fit.json")
    if os.path.exists(out) and not a.force:
        print("exists", out)
        return
    model, data, comps, hg, info = setup(a)
    print(json.dumps(info), flush=True)
    start = dict(dmod=a.dmod, av=a.av, alpha=np.array([1.3, 2.3]), fb=a.fb)
    if a.zp_g != 0.0:
        start["zp"] = np.array([a.zp_g, 0.0])          # fixed g zero point (model g + zp_g)
    fit = (() if a.fix_dist else ("dmod", "av")) + (("alpha", "fb") if a.free_imf else ("fb",) if a.free_fb else ())
    priors = dict(dmod=(a.dmod, 0.3), av=(a.av, 0.3))
    if a.fb_sigma:
        priors["fb"] = (a.fb, a.fb_sigma)
    if a.free_imf:
        priors["alpha"] = (np.array([1.3, 2.3]), np.array([0.3, 0.5]))
    sfh_prior = None
    if a.sfh_prior:      # JSON text or a file holding it (sbatch --export splits on commas)
        sfh_prior = json.load(open(a.sfh_prior)) if os.path.exists(a.sfh_prior) else json.loads(a.sfh_prior)
    post = Posterior(model, data, start, fit=fit, bkg=a.bkg, priors=priors, sfh_prior=sfh_prior,
                     components=comps + [("field", "field", "field")] * model.ntemp if sfh_prior else None)
    t0 = time.time()
    res, finfo = fast_fit(post, nchains=a.nchains, nwarmup=a.nwarmup, ndraws=a.ndraws, seed=a.seed)
    tfit = time.time() - t0
    th_map = np.asarray(finfo["theta_map"])
    pm = post.physical(th_map[None])
    pmap = {k: np.asarray(v[0]) for k, v in pm.items()}
    pfull = dict(start)
    pfull.update({k: jnp.asarray(v) for k, v in pmap.items()})
    hmod = np.asarray(jax.jit(model.hess)(pfull))
    from popjax.hess import poisson_lr
    plr = float(poisson_lr(jnp.asarray(hmod + a.bkg), jnp.asarray(data)))
    ms = res.samples["mass"].reshape(-1, model.nmass)
    d = res.diagnostics
    rec = dict(info=info, comps=comps, config=vars(a), fit_seconds=tfit, ok=bool(finfo.get("ok", True)),
               map={k: np.asarray(v).tolist() for k, v in pmap.items()},
               post={k: np.quantile(v.reshape(-1, *v.shape[2:]), [0.16, 0.5, 0.84], axis=0).tolist()
                     for k, v in res.samples.items()},
               plr_map=plr, nbins_model_gt_half=int((hmod > 0.5).sum()),
               diagnostics={k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in d.items()
                            if k != "logdensity" and np.size(v) < 5000})
    np.savez_compressed(os.path.join(a.outdir, "samples.npz"), mass=ms.astype(np.float32),
                        **{k: res.samples[k].reshape(-1, *res.samples[k].shape[2:]).astype(np.float32)
                           for k in res.samples if k != "mass"},
                        data=data, model_map=hmod.astype(np.float32),
                        basis_map=np.asarray(jax.jit(model.basis)(pfull)).astype(np.float32),
                        color_edges=hg.color_edges, mag_edges=hg.mag_edges)
    with open(out + ".tmp", "w") as fo:
        json.dump(rec, fo, indent=1, default=float)
    os.replace(out + ".tmp", out)
    print(f"fit {tfit:.0f}s ok={rec['ok']} PLR(MAP)={plr:.0f} over {rec['nbins_model_gt_half']} bins",
          {k: rec["post"][k] for k in rec["post"] if k != "mass"}, flush=True)


def cmd_mock(a):
    """thestorm's solution through the popjax model: its PLR on the real data,
    and a Poisson mock of it to fit with popjax (``fit --mock-hess``).

    Each thestorm age bin's mass (SFR x width) is spread over the --fehs
    components with a Gaussian in [Fe/H] centered on log(Z/0.0152) with width
    sigma_Z / (Z ln 10) (at least --mock-min-sig), using thestorm's own age
    bins.  dmod/av/fb/qmin are the given values (thestorm: 18.5, 0, 0.5,
    0.1).  The field template amplitudes come from --field-amps (a fit.json)
    or are 1.  The stellar part is scaled so the total matches the data.
    """
    import jax
    import jax.numpy as jnp
    from scipy.stats import norm
    from popjax.hess import poisson_lr

    os.makedirs(a.outdir, exist_ok=True)
    st = read_thestorm(a.thestorm)
    eg = np.concatenate([st["age_lo"], st["age_hi"][-1:]])
    if np.any(np.abs(st["age_lo"][1:] - st["age_hi"][:-1]) > 1e-6):
        raise ValueError("thestorm age bins are not contiguous")
    eg[0] = max(eg[0], 0.031)
    model, data, comps, hg, info = setup(a, edges_gyr=eg)
    nb = len(eg) - 1
    fehs = np.asarray(a.fehs, float)
    fe_edges = np.concatenate([[-np.inf], 0.5 * (fehs[1:] + fehs[:-1]), [np.inf]])
    mst = np.zeros(model.ncomp)
    for k in range(nb):
        m = st["sfr"][k] * (st["age_hi"][k] - st["age_lo"][k]) * 1e9
        z = st["z"][k]
        if not (m > 0 and np.isfinite(z) and z > 0):
            continue
        c = np.log10(z / 0.0152)
        sig = max(st["zsig"][k] / (z * np.log(10)) if np.isfinite(st["zsig"][k]) else 0.0, a.mock_min_sig)
        w = np.diff(norm.cdf((fe_edges - c) / sig))
        for j in range(len(fehs)):
            mst[j * nb + k] = m * w[j]
    amps = np.ones(model.ntemp)
    if a.field_amps:
        fm = json.load(open(a.field_amps))["map"]["mass"]
        amps = np.asarray(fm[-model.ntemp:], float)
    p = dict(dmod=a.dmod, av=a.av, alpha=jnp.array([1.3, 2.3]), fb=a.fb)
    hess = jax.jit(model.hess)
    H1 = np.asarray(hess({**p, "mass": jnp.asarray(np.concatenate([mst, np.zeros(model.ntemp)]), jnp.float32)}))
    Hf = np.asarray(hess({**p, "mass": jnp.asarray(np.concatenate([np.zeros(model.ncomp), amps]), jnp.float32)}))
    scale = (data.sum() - Hf.sum()) / H1.sum()
    expect = scale * H1 + Hf
    plr = float(poisson_lr(jnp.asarray(expect + a.bkg), jnp.asarray(data)))
    mock = np.random.default_rng(a.seed).poisson(expect + a.bkg).astype(float)
    np.savez_compressed(os.path.join(a.outdir, "mock_hess.npz"), data=mock, expect=expect.astype(np.float32))
    np.savez_compressed(os.path.join(a.outdir, "samples.npz"), data=data, model_map=expect.astype(np.float32),
                        color_edges=hg.color_edges, mag_edges=hg.mag_edges)
    rec = dict(info=info, plr_real_data=plr, nbins_model_gt_half=int((expect > 0.5).sum()), scale=float(scale),
               total_mass=float(scale * mst.sum()), field_amps=amps.tolist(), age_edges_gyr=eg.tolist(),
               fehs=fehs.tolist(), mass_true=(scale * mst).tolist(), config=vars(a))
    json.dump(rec, open(os.path.join(a.outdir, "mock.json"), "w"), indent=1, default=float)
    print(f"thestorm solution through popjax: PLR {plr:.0f} on the real data over {rec['nbins_model_gt_half']} bins; "
          f"mock with {mock.sum():.0f} stars -> {a.outdir}/mock_hess.npz", flush=True)


def read_thestorm(fn):
    """thestorm_sol_vs_time.out: age_lo age_hi SFR err errS errP Zmean Zsig frac."""
    t = np.loadtxt(fn)
    return dict(age_lo=t[:, 0], age_hi=t[:, 1], sfr=t[:, 2], err=t[:, 3], z=t[:, 6], zsig=t[:, 7])


def cmd_compare(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rec = json.load(open(os.path.join(a.outdir, "fit.json")))
    s = np.load(os.path.join(a.outdir, "samples.npz"))
    comps = rec["comps"]
    ms = s["mass"][:, : len(comps)]
    lo = np.array([c[0] for c in comps]); hi = np.array([c[1] for c in comps]); fe = np.array([c[2] for c in comps])
    edges = np.unique(np.concatenate([lo, hi]))
    nb = len(edges) - 1
    ib = np.searchsorted(edges, lo)
    dt = np.diff(10 ** edges)
    mass_age = np.stack([ms[:, ib == k].sum(1) for k in range(nb)], 1)          # (ndraw, nb)
    sfr = mass_age / dt[None]                                                   # Msun / yr
    with np.errstate(invalid="ignore", divide="ignore"):
        feh_age = np.stack([(ms[:, ib == k] * fe[ib == k]).sum(1) / ms[:, ib == k].sum(1) for k in range(nb)], 1)
    q = lambda x: np.nanquantile(x, [0.16, 0.5, 0.84], axis=0)
    ts = read_thestorm(a.thestorm)
    area = a.area_pc2
    # thestorm SFR is per unit area (its intmother / areareg normalization); put both on Msun/yr/kpc^2
    pj_sfr = q(sfr) / (area / 1e6)
    # thestorm sol_vs_time uses finer (shifted) bins: rebin to ours by mass in each of our bins
    ts_edges = np.concatenate([ts["age_lo"], ts["age_hi"][-1:]])
    ts_mass = ts["sfr"] * np.diff(ts_edges) * 1e9                                # arbitrary units x yr
    gyr = 10 ** edges / 1e9
    cum = np.concatenate([[0], np.cumsum(ts_mass)])
    ts_rebin = np.diff(np.interp(gyr, ts_edges, cum))
    frac_pj = q(mass_age / mass_age.sum(1, keepdims=True))
    frac_ts = ts_rebin / ts_rebin.sum()
    zsun = 0.0152
    ts_feh = np.log10(np.maximum(ts["z"], 1e-6) / zsun)
    cum_pj = q(np.cumsum(mass_age[:, ::-1], 1)[:, ::-1] / mass_age.sum(1, keepdims=True))
    cum_ts = np.cumsum(frac_ts[::-1])[::-1]
    out = dict(age_edges_gyr=gyr.tolist(), mass_frac_popjax=frac_pj.tolist(), mass_frac_thestorm=frac_ts.tolist(),
               cumulative_popjax=cum_pj.tolist(), cumulative_thestorm=cum_ts.tolist(),
               mean_feh_popjax=q(feh_age).tolist(),
               total_mass_popjax=q(mass_age.sum(1)).tolist(), sfr_density_popjax=pj_sfr.tolist(),
               t50_popjax=None, t50_thestorm=None)
    def tq(cumfrac, f):
        """Lookback age (Gyr) by which a fraction f of the mass had formed.
        cumfrac[k] = fraction of the mass older than the lower edge gyr[k]."""
        c = np.asarray(cumfrac)
        return float(np.interp(1 - f, c[::-1], gyr[:-1][::-1]))
    out["t50_popjax"] = [tq(c, 0.5) for c in cum_pj]
    out["t50_thestorm"] = tq(cum_ts, 0.5)
    out["t90_popjax"] = [tq(c, 0.9) for c in cum_pj]
    out["t90_thestorm"] = tq(cum_ts, 0.9)
    with open(os.path.join(a.outdir, "compare.json"), "w") as fo:
        json.dump(out, fo, indent=1)

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    x = 0.5 * (gyr[1:] + gyr[:-1])
    ax[0].step(gyr[:-1], frac_pj[1] / np.diff(gyr), where="post", color="C0", label=f"popjax ({a.label})")
    ax[0].fill_between(gyr[:-1], frac_pj[0] / np.diff(gyr), frac_pj[2] / np.diff(gyr), step="post", color="C0", alpha=0.3)
    ax[0].step(gyr[:-1], frac_ts / np.diff(gyr), where="post", color="C3", label="thestorm (BaSTI)")
    ax[0].set_xlabel("age (Gyr)"); ax[0].set_ylabel("fraction of mass formed per Gyr"); ax[0].legend()
    ax[1].plot(gyr[:-1], cum_pj[1], color="C0", label="popjax")
    ax[1].fill_between(gyr[:-1], cum_pj[0], cum_pj[2], color="C0", alpha=0.3)
    ax[1].plot(gyr[:-1], cum_ts, color="C3", label="thestorm")
    ax[1].set_xlabel("age (Gyr)"); ax[1].set_ylabel("cumulative mass fraction (formed before age)"); ax[1].legend()
    fq = q(feh_age)
    ax[2].errorbar(x, fq[1], yerr=[fq[1] - fq[0], fq[2] - fq[1]], fmt="o", color="C0", ms=3, label="popjax mean [Fe/H]")
    tx = 0.5 * (ts["age_lo"] + ts["age_hi"])
    good = ts["sfr"] > 0
    ax[2].plot(tx[good], ts_feh[good], "s", color="C3", ms=3, label="thestorm log(Z/0.0152)")
    ax[2].set_xlabel("age (Gyr)"); ax[2].set_ylabel("[Fe/H]"); ax[2].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(a.outdir, "sfh_vs_thestorm.png"), dpi=110)

    # Hess diagrams: data, model, residual
    dat, mod = s["data"], s["model_map"] + rec["config"]["bkg"]
    ce, me = s["color_edges"], s["mag_edges"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 6), sharey=True)
    vmax = np.percentile(dat[dat > 0], 99.5)
    for k, (img, t) in enumerate([(dat, "SMASH Field 55"), (mod, "popjax MAP model")]):
        ax[k].imshow(np.log10(np.maximum(img.T, 0.1)), origin="lower", aspect="auto", extent=[ce[0], ce[-1], me[0], me[-1]],
                     vmin=-1, vmax=np.log10(vmax), cmap="viridis")
        ax[k].set_title(t); ax[k].set_xlabel("g - i")
    r = (dat - mod) / np.sqrt(mod)
    im = ax[2].imshow(r.T, origin="lower", aspect="auto", extent=[ce[0], ce[-1], me[0], me[-1]], vmin=-5, vmax=5, cmap="RdBu_r")
    ax[2].set_title("(data - model) / sqrt(model)"); ax[2].set_xlabel("g - i")
    ax[0].set_ylabel("i"); ax[0].invert_yaxis()
    fig.colorbar(im, ax=ax[2])
    fig.tight_layout()
    fig.savefig(os.path.join(a.outdir, "hess_data_model.png"), dpi=110)
    print(json.dumps({k: v for k, v in out.items() if k.startswith(("t50", "t90", "total"))}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fit", "compare", "mock"])
    ap.add_argument("--obs"); ap.add_argument("--field"); ap.add_argument("--grid"); ap.add_argument("--bc")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--thestorm", help="thestorm_sol_vs_time.out")
    ap.add_argument("--area-pc2", type=float, default=295746.24124303897, help="thestorm areareg")
    ap.add_argument("--fehs", type=float, nargs="+", default=[-2.0, -1.5, -1.25, -1.0, -0.75, -0.5, -0.25, 0.0])
    ap.add_argument("--color-range", type=float, nargs=2, default=[-0.6, 2.6])
    ap.add_argument("--mag-range", type=float, nargs=2, default=[15.5, 23.5])
    ap.add_argument("--dcolor", type=float, default=0.05); ap.add_argument("--dmag", type=float, default=0.1)
    ap.add_argument("--step", type=float, default=0.01)
    ap.add_argument("--nsub", type=int, default=4); ap.add_argument("--nq", type=int, default=20)
    ap.add_argument("--err-floor", type=float, default=0.01)
    ap.add_argument("--wing-frac", type=float, default=0.0, help="fraction of stars in a broad error component")
    ap.add_argument("--wing-scale", type=float, default=3.0, help="sigma multiplier of the broad component")
    ap.add_argument("--ast", default=None,
                    help="artificial-star file (MATCH .fake, FITS, .npz or ASCII table); replaces the analytic "
                         "errors and completeness")
    ap.add_argument("--ast-cols", nargs=4, default=None, metavar=("G_IN", "I_IN", "G_OUT", "I_OUT"),
                    help="column names in --ast (default a_in b_in a_out b_out)")
    ap.add_argument("--ast-split", type=float, nargs="*", default=None,
                    help="dI class edges for correlated errors (default popjax's DEFAULT_SPLIT; give none for "
                         "independent bands)")
    ap.add_argument("--ast-extra-sigma", type=float, default=0.0,
                    help="extra Gaussian scatter [mag] convolved into the AST kernels (both bands)")
    ap.add_argument("--ast-debias", action="store_true",
                    help="with --ast: subtract the median output - input offset of stars with input i < 21")
    ap.add_argument("--ast-scale", type=float, default=1.0,
                    help="with --ast: multiply each star's output - input deviation (about the median offset) by this")
    ap.add_argument("--ast-use", choices=("both", "kernels", "comp"), default="both",
                    help="with --ast: use both AST completeness and kernels, or only the kernels (analytic "
                         "completeness from --comp-*), or only the completeness (analytic kernels)")
    ap.add_argument("--ast-comp-shift", type=float, default=0.0,
                    help="with --ast: shift the AST completeness by this many mag (negative = brighter limit)")
    ap.add_argument("--deredden", action="store_true",
                    help="correct each star to the median map E(B-V) of the field (removes differential reddening)")
    ap.add_argument("--comp-alpha", type=float, default=2.63)
    ap.add_argument("--comp-method", choices=["err", "lf"], default="err")
    ap.add_argument("--comp-err", type=float, default=0.2)
    ap.add_argument("--comp-shift", type=float, default=0.0, help="add to both 50%% completeness mags (profile scans)")
    ap.add_argument("--dmod", type=float, default=18.5); ap.add_argument("--av", type=float, default=0.26)
    ap.add_argument("--bkg", type=float, default=0.05)
    ap.add_argument("--field-split-i", type=float, nargs="*", default=[],
                    help="apparent-i edges splitting the field template into pieces with free amplitudes")
    ap.add_argument("--field-split-gi", type=float, nargs="*", default=[], help="g-i edges, likewise")
    ap.add_argument("--foreground", choices=("field", "mw"), default="field",
                    help="field: thestorm's field CMD (--field, --field-split-*); mw: popjax.milkyway model "
                         "(thin disk, thick disk, halo templates)")
    ap.add_argument("--mw-area", type=float, default=None, help="field solid angle (deg2); default: catalog footprint")
    ap.add_argument("--mw-av", type=float, default=None, help="MW dust A_V at infinity (default --av)")
    ap.add_argument("--mw-hdust", type=float, default=125.0, help="MW dust scale height (pc)")
    ap.add_argument("--mw-nfeh", type=int, default=5, help="[Fe/H] nodes per MW component")
    ap.add_argument("--mw-fb", type=float, default=0.3, help="binary fraction of the MW populations")
    ap.add_argument("--mw-params", default=None,
                    help="JSON (or file) overriding JURIC08 component parameters, e.g. mw_structure.py output")
    ap.add_argument("--galaxies", action="store_true", help="add a smooth background-galaxy template")
    ap.add_argument("--gal-slope", type=float, default=0.35, help="galaxy counts d log N / di (dex/mag)")
    ap.add_argument("--gal-color", type=float, default=1.4, help="galaxy mean g-i (mag)")
    ap.add_argument("--gal-sigma", type=float, default=0.5, help="galaxy g-i dispersion (mag)")
    ap.add_argument("--gal-on", type=float, default=20.0, help="galaxy logistic turn-on i (mag)")
    ap.add_argument("--free-imf", action="store_true")
    ap.add_argument("--fb-sigma", type=float, default=0.0, help="with --free-fb: Normal prior width on fb around --fb")
    ap.add_argument("--fix-dist", action="store_true", help="hold dmod and av fixed at --dmod/--av (as thestorm does)")
    ap.add_argument("--fb", type=float, default=0.5, help="binary fraction (start value, or fixed)")
    ap.add_argument("--free-fb", action="store_true", help="fit fb (flat on [0,1]) with the IMF fixed")
    ap.add_argument("--qmin", type=float, default=0.1, help="minimum binary mass ratio (flat q in [qmin, 1])")
    ap.add_argument("--photometry", choices=("bc", "grid"), default="bc",
                    help="model mags from the MIST BC tables (bc) or the grid's own mags (grid, e.g. BaSTI/PARSEC DECam)")
    ap.add_argument("--hb-spread", type=float, default=0.0, help="HB mass-loss spread (Msun), CMDModel(hb_spread=)")
    ap.add_argument("--hb-nodes", type=int, default=4)
    ap.add_argument("--zp-g", type=float, default=0.0, help="fixed zero-point offset added to model g")
    ap.add_argument("--sfh-prior", default=None, help="JSON dict (or a file with it) passed to Posterior(sfh_prior=...)")
    ap.add_argument("--nchains", type=int, default=4); ap.add_argument("--nwarmup", type=int, default=300)
    ap.add_argument("--ndraws", type=int, default=500); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--mock-hess", default=None, help="fit: use this npz's 'data' Hess diagram instead of the catalog")
    ap.add_argument("--field-amps", default=None, help="mock: fit.json whose field-template amplitudes to use")
    ap.add_argument("--mock-min-sig", type=float, default=0.05, help="mock: minimum [Fe/H] width per age bin")
    ap.add_argument("--label", default="MIST", help="isochrone set name for the SFH plot legend")
    a = ap.parse_args()
    {"fit": cmd_fit, "compare": cmd_compare, "mock": cmd_mock}[a.cmd](a)


if __name__ == "__main__":
    main()
