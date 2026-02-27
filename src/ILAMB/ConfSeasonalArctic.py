# ConfSeasonalArctic.py
import os
import glob
import numpy as np
import cftime
import matplotlib.pyplot as plt
from cf_units import Unit
from netCDF4 import Dataset

from ILAMB import Post as post
from ILAMB import ilamblib as il
from ILAMB.Confrontation import Confrontation
from ILAMB.Variable import Variable


# ============================================================
# Helper Functions
# ============================================================
def _mean_annual_cycle_daily(time_nums, data, calendar="days since 1850-1-1"):
    """
    Builds a 365-day mean climatology from daily time series.
    Leap day (DOY 366) is folded into DOY 365.
    Returns (doy, climatology) with doy = 1..365.
    """
    dtimes = cftime.num2date(time_nums, calendar)
    doy = np.array([d.timetuple().tm_yday for d in dtimes], dtype=int)
    doy[doy == 366] = 365

    t = np.arange(1, 366, dtype=float)
    clim = np.full(365, np.nan, dtype=float)

    # handle masked arrays
    if hasattr(data, "mask"):
        data = np.ma.filled(data, np.nan)

    for i, day in enumerate(t.astype(int)):
        sel = np.where(doy == day)[0]
        if sel.size > 0:
            clim[i] = np.nanmean(data[sel])

    return t, clim


def _seasonal_metrics_from_cycle(doy, vals, frac=0.15):
    """
    Extract peak value, peak DOY, SOS, EOS, and season length from a climatology
    using a fractional threshold of the peak.
    """
    if vals is None or np.all(np.isnan(vals)):
        return np.nan, np.nan, np.nan, np.nan, np.nan

    peak = float(np.nanmax(vals))
    peak_idx = int(np.nanargmax(vals))
    peak_doy = float(doy[peak_idx])

    thresh = frac * peak
    above = vals >= thresh
    if not np.any(above):
        return peak, peak_doy, np.nan, np.nan, np.nan

    sos = float(doy[int(np.argmax(above))])
    eos = float(doy[int(len(above) - np.argmax(above[::-1]) - 1)])

    length = eos - sos + 1.0
    if length < 0:
        length += 365.0

    return peak, peak_doy, sos, eos, float(length)


def _circ_dist(a1, a2, period=365.0):
    """Shortest circular distance between two DOYs."""
    if np.isnan(a1) or np.isnan(a2):
        return np.nan
    d = np.fmod(np.abs(a1 - a2), period)
    return float(np.minimum(d, period - d))


def _safe_1d_site_series(var):
    """
    ILAMB point data sometimes arrives as (time,site).
    Return a 1D time series by taking the first site if needed.
    """
    x = var.data
    if hasattr(x, "mask"):
        x = np.ma.filled(x, np.nan)
    if x is None:
        return None
    x = np.asarray(x)
    if x.ndim == 1:
        return x
    # common case: (time, nsite)
    if x.ndim == 2:
        return x[:, 0]
    # fallback: flatten time-leading
    return x.reshape((x.shape[0], -1))[:, 0]


# ============================================================
# Confrontation Class
# ============================================================
class ConfSeasonalArctic(Confrontation):
    """
    Seasonal confrontation using daily data.
    - Builds a 365-day mean annual cycle
    - Extracts metrics (Peak, Peak DOY, SOS/EOS/Length) using threshold frac of peak
    - Produces Cartesian annual cycle + Polar clock plot
    """

    def __init__(self, **keywords):
        super(ConfSeasonalArctic, self).__init__(**keywords)

        pages = []
        pages.append(post.HtmlPage("MeanState", "Mean State"))
        pages[-1].setHeader("CNAME / RNAME / MNAME")
        pages[-1].setSections(["Seasonal Cycle", "Polar Clock", "Seasonal Metrics"])

        pages.append(post.HtmlAllModelsPage("AllModels", "All Models"))
        pages[-1].setHeader("CNAME / RNAME")
        pages[-1].setSections([])
        pages[-1].setRegions(self.regions)

        pages.append(post.HtmlPage("DataInformation", "Data Information"))
        pages[-1].setSections([])
        pages[-1].text = "\n"
        # same pattern as your working script
        try:
            with Dataset(self.source) as dset:
                for attr in dset.ncattrs():
                    a = dset.getncattr(attr)
                    if "astype" in dir(a):
                        a = a.astype("str")
                    if "encode" in dir(a):
                        a = a.encode("ascii", "ignore")
                    pages[-1].text += "<p><b>&nbsp;&nbsp;%s:&nbsp;</b>%s</p>\n" % (attr, a)
        except Exception:
            pages[-1].text += "<p><b>&nbsp;&nbsp;Note:&nbsp;</b>Could not read source file attributes.</p>\n"

        self.layout = post.HtmlLayout(pages, self.longname)

        # threshold fraction for SOS/EOS metrics
        self.threshold_frac = float(getattr(self, "threshold_frac", 0.15))

    def stageData(self, m):
        """Load and make obs/model comparable (same pattern as ConfDiurnal / your old script)."""
        obs = Variable(
            filename=self.source,
            variable_name=self.variable,
            alternate_vars=self.alternate_vars,
            convert_calendar=False,
        )
        if obs.time is None:
            raise il.NotTemporalVariable()
        self.pruneRegions(obs)

        mod = m.extractTimeSeries(
            self.variable,
            alt_vars=self.alternate_vars,
            expression=self.derived,
            convert_calendar=False,
            lats=None if obs.spatial else obs.lat,
            lons=None if obs.spatial else obs.lon,
        )

        # Handle molar mass conversions (consistent behavior)
        if np.any([Unit(u).is_convertible("g") for u in mod.unit.split()]) and np.any(
            [Unit(u).is_convertible("mol") for u in obs.unit.split()]
        ):
            if self.variable in ["gpp", "nee", "reco"]:
                mod.unit = str(Unit(mod.unit) / Unit("12.0107 g mol-1"))

        obs, mod = il.MakeComparable(
            obs, mod, clip_ref=True, prune_sites=True, allow_diff_times=True
        )
        return obs, mod

    def confront(self, m):
        obs, mod = self.stageData(m)

        oseries = _safe_1d_site_series(obs)
        mseries = _safe_1d_site_series(mod)

        # Build 365-day climatologies
        ot, oclim = _mean_annual_cycle_daily(obs.time, oseries)
        mt, mclim = _mean_annual_cycle_daily(mod.time, mseries)

        # Extract metrics
        o_peak, o_peak_doy, o_sos, o_eos, o_len = _seasonal_metrics_from_cycle(
            ot, oclim, self.threshold_frac
        )
        m_peak, m_peak_doy, m_sos, m_eos, m_len = _seasonal_metrics_from_cycle(
            mt, mclim, self.threshold_frac
        )

        # Scores (same spirit as your earlier daily draft)
        a = np.log(0.1) / 0.5

        den_len = max(o_len if not np.isnan(o_len) else 1.0, 1.0)
        S_start = np.exp(a * _circ_dist(o_sos, m_sos) / den_len) if not np.isnan(o_sos) else np.nan
        S_end   = np.exp(a * _circ_dist(o_eos, m_eos) / den_len) if not np.isnan(o_eos) else np.nan
        S_peak  = 1.0 - min(_circ_dist(o_peak_doy, m_peak_doy) / (365.0 / 2.0), 1.0) if not np.isnan(o_peak_doy) else np.nan

        den_amp = max(abs(o_peak) if not np.isnan(o_peak) else 1.0, 1e-12)
        S_amp   = np.exp(-abs(o_peak - m_peak) / den_amp) if not np.isnan(o_peak) else np.nan

        # Write results for this model
        outfname = os.path.join(self.output_path, "%s_%s.nc" % (self.name, m.name))
        with Dataset(outfname, "w") as results:
            results.setncatts({"name": m.name, "color": m.color, "weight": self.cweight})

            # Metrics (model + obs for convenience, like your working script writes both cycles)
            Variable(name="Season Length global", unit="d", data=m_len).toNetCDF4(results, group="MeanState")
            Variable(name="Season Start global", unit="d", data=m_sos).toNetCDF4(results, group="MeanState")
            Variable(name="Season End global", unit="d", data=m_eos).toNetCDF4(results, group="MeanState")
            Variable(name="Season Peak DOY global", unit="d", data=m_peak_doy).toNetCDF4(results, group="MeanState")
            Variable(name="Season Peak Value global", unit=mod.unit, data=m_peak).toNetCDF4(results, group="MeanState")

            Variable(name="Season Beginning Score global", unit="1", data=S_start).toNetCDF4(results, group="MeanState")
            Variable(name="Season Ending Score global", unit="1", data=S_end).toNetCDF4(results, group="MeanState")
            Variable(name="Season Peak Timing Score global", unit="1", data=S_peak).toNetCDF4(results, group="MeanState")
            Variable(name="Season Amplitude Score global", unit="1", data=S_amp).toNetCDF4(results, group="MeanState")

            # Cycles (store both here so modelPlots only needs this file)
            Variable(name="season_cycle_model", unit=mod.unit, time=mt, data=mclim).toNetCDF4(results, group="MeanState")
            Variable(name="season_cycle_ref", unit=obs.unit, time=ot, data=oclim).toNetCDF4(results, group="MeanState")

            results.setncattr("complete", 1)

        # Optional separate benchmark file (kept for ILAMB conventions)
        if not self.master:
            return
        bname = os.path.join(self.output_path, "%s_Benchmark.nc" % self.name)
        with Dataset(bname, "w") as results:
            results.setncatts(
                {"name": "Benchmark", "color": np.asarray([0.5, 0.5, 0.5]), "weight": self.cweight}
            )
            Variable(name="Season Length global", unit="d", data=o_len).toNetCDF4(results, group="MeanState")
            Variable(name="Season Start global", unit="d", data=o_sos).toNetCDF4(results, group="MeanState")
            Variable(name="Season End global", unit="d", data=o_eos).toNetCDF4(results, group="MeanState")
            Variable(name="Season Peak DOY global", unit="d", data=o_peak_doy).toNetCDF4(results, group="MeanState")
            Variable(name="Season Peak Value global", unit=obs.unit, data=o_peak).toNetCDF4(results, group="MeanState")
            Variable(name="season_cycle_ref", unit=obs.unit, time=ot, data=oclim).toNetCDF4(results, group="MeanState")
            results.setncattr("complete", 1)

    def determinePlotLimits(self):
        """Compute plot limits (max radius for cycle plots)."""
        self.limits = {"season": 0.0}
        for fname in glob.glob(os.path.join(self.output_path, "*.nc")):
            try:
                with Dataset(fname) as d:
                    if "MeanState" not in d.groups:
                        continue
                    g = d.groups["MeanState"]
                    for vname, var in g.variables.items():
                        if "season_cycle" in vname:
                            dat = var[:]
                            try:
                                vmax = float(np.nanmax(dat))
                                self.limits["season"] = max(self.limits["season"], vmax)
                            except Exception:
                                pass
            except Exception:
                pass

    def modelPlots(self, m):
        """Plot annual cycle (Cartesian) and polar clock."""
        fname = "%s/%s_%s.nc" % (self.output_path, self.name, m.name)
        if not os.path.isfile(fname):
            return

        page = [p for p in self.layout.pages if "MeanState" in p.name][0]

        obs = Variable(filename=fname, variable_name="season_cycle_ref", groupname="MeanState")
        mod = Variable(filename=fname, variable_name="season_cycle_model", groupname="MeanState")

        # read metrics if present
        with Dataset(fname) as d:
            g = d.groups["MeanState"]
            o_sos = g.variables.get("Season Start global", None)
            o_eos = g.variables.get("Season End global", None)
            o_peak_t = g.variables.get("Season Peak DOY global", None)
            o_peak_v = g.variables.get("Season Peak Value global", None)
            m_sos = o_sos[:] if o_sos is not None else np.nan
            m_eos = o_eos[:] if o_eos is not None else np.nan
            m_peak_t = o_peak_t[:] if o_peak_t is not None else np.nan
            m_peak_v = o_peak_v[:] if o_peak_v is not None else np.nan

        doy = np.arange(1, 366)

        # Cartesian plot
        fig, ax = plt.subplots(figsize=(8, 4.5), tight_layout=True)
        ax.plot(doy, obs.data, "k", lw=2, alpha=0.7, label="Benchmark (obs)")
        ax.plot(doy, mod.data, color=m.color, lw=2, label=m.name)

        # Markings (optional; only if numeric)
        try:
            if not np.isnan(m_sos):
                ax.axvline(float(m_sos), color=m.color, ls="--", lw=1)
            if not np.isnan(m_eos):
                ax.axvline(float(m_eos), color=m.color, ls="--", lw=1)
            if not np.isnan(m_peak_t) and not np.isnan(m_peak_v):
                ax.plot(float(m_peak_t), float(m_peak_v), "o", color=m.color)
        except Exception:
            pass

        ax.set_xlabel("Day of Year")
        ax.set_ylabel(post.UnitStringToMatplotlib(obs.unit))
        ax.set_ylim(0, self.limits["season"] * 1.1 if self.limits["season"] > 0 else None)
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False)

        png_cart = "%s/%s_seasonal_cycle.png" % (self.output_path, m.name)
        plt.savefig(png_cart)
        plt.close()
        page.addFigure("Seasonal Cycle", "seasonal_cycle", "%s_seasonal_cycle.png" % m.name, side="SEASONAL")

        # Polar clock plot
        fig = plt.figure(figsize=(6, 6))
        ax = plt.subplot(111, polar=True)
        angles = 2 * np.pi * (doy - 1) / 365.0

        angles_plot = np.append(angles, angles[0])
        obs_plot = np.append(obs.data, obs.data[0])
        mod_plot = np.append(mod.data, mod.data[0])

        ax.plot(angles_plot, obs_plot, color="black", lw=3, label="Benchmark (obs)")
        ax.plot(angles_plot, mod_plot, color=m.color, lw=3, label=m.name)

        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)

        month_days = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334])
        month_angles_deg = month_days * 360 / 365.0
        month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        ax.set_thetagrids(month_angles_deg, labels=month_labels)

        ax.set_rlim(0, self.limits["season"] * 1.1 if self.limits["season"] > 0 else None)
        ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.10), frameon=False)

        png_polar = "%s/%s_polar_clock.png" % (self.output_path, m.name)
        plt.tight_layout()
        plt.savefig(png_polar)
        plt.close()
        page.addFigure("Polar Clock", "polar_clock", "%s_polar_clock.png" % m.name, side="POLAR")

    def compositePlots(self):
        # prevent base class from expecting standard sections you don't populate
        pass
