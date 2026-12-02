import numpy as np


def inject_stellar_flare(lightcurve, amplitude=0.005, rise_time=0.01, decay_time=0.05, rng=None):
    if rng is None:
        rng = np.random.default_rng()

    time = np.asarray(lightcurve.time.value, dtype=float)
    flux = np.asarray(lightcurve.flux.value, dtype=float)

    valid = np.isfinite(time) & np.isfinite(flux)

    if valid.sum() < 10:
        raise ValueError("Not enough valid observations for flare injection.")

    baseline = np.median(flux[valid])

    if baseline <= 0:
        raise ValueError("Median flux must be positive.")

    # Keep the flare peak away from the edges where possible.
    margin = 3 * decay_time
    lower = time[valid].min() + margin
    upper = time[valid].max() - margin

    if lower < upper:
        peak_time = rng.uniform(lower, upper)
    else:
        peak_time = rng.uniform(time[valid].min(), time[valid].max())

    dt = time - peak_time

    profile = np.where(dt < 0, np.exp(-0.5 * (dt / rise_time) ** 2), np.exp(-dt / decay_time))

    modified_flux = flux.copy()
    modified_flux[valid] += (amplitude * baseline * profile[valid])

    modified_lc = lightcurve.copy()
    modified_lc.flux = modified_flux * lightcurve.flux.unit

    return modified_lc