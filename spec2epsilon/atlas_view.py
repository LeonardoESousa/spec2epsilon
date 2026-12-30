"""Streamlit view for the offline published-data collection."""
import plotly.graph_objects as go
import streamlit as st

from spec2epsilon.atlas import benchmark, published, solvent_stats, solvents

from spec2epsilon.advice import recommendations, exclusions
from spec2epsilon.denominator import profile


@st.cache_data(show_spinner=False)
def diagnostics(raw, standard):
    points = benchmark(standard=standard, data=raw)[1]
    report = recommendations(points)
    stats, curve, _ = profile(points[~points.solvent.isin(exclusions(report))])
    return report, stats, curve


GUIDE = ("Emission reliability uses leave-one-solvent-out Q². Strong ≥ 0.80, moderate ≥ 0.50, "
         "weak below 0.50. These are screening thresholds. A flat response or fewer than four "
         "usable solvents cannot be rated. Check χ and its uncertainty before inferring ε.")

TEAL, AMBER = "#00877F", "#DA752F"


def _download(label, frame, name):
    st.download_button(label, frame.to_csv(index=False).encode("utf-8-sig"), name, "text/csv")


def render_atlas():
    st.subheader("Solvent atlas")
    st.markdown("How well does each probe predict fluorescence in a solvent left out of the fit?")
    raw = published()
    left, right = st.columns(2)
    standard = left.radio("Solvent constants", ["Literature defaults", "Source constants where available"], horizontal=True) == "Literature defaults"
    report, stats_n, curve = diagnostics(raw, standard)
    with st.expander("Solvent recommendations"):
        st.caption("Protic solvents are excluded on physical grounds. Other exclusions require "
                   "at least three source groups, two-thirds wins and median paired gain above "
                   "0.005 in absolute dielectric response error. Positive gains favor omission. "
                   "Protic tests omit empirically excluded aprotics. Columns with_all_* retain them. Evidence applies the same test to every candidate.")
        st.dataframe(report, hide_index=True)
    with st.expander("Response denominator"):
        st.caption("Same n in [0, 1] in both terms. Recommended solvents only. Test error is evaluated "
                   "by leaving out each source group during tuning. Calibration uses n = 1.")
        st.dataframe([dict(metric=k, best_n=v["n"], fixed=v["baseline"], nested=v["nested"])
                      for k,v in stats_n.items() if isinstance(v, dict)], hide_index=True)
        st.line_chart(curve.set_index("n")["alpha"])
        _download("Download scan", curve, "denominator.csv")
    omit = right.multiselect("Test only (exclude from calibration)", sorted(solvents().Solvent))
    try:
        fits, points = benchmark(standard, omit, raw)
    except ValueError as exc:
        st.warning(str(exc))
        return
    cols = st.columns(4)
    cols[0].metric("Emission series", len(fits))
    cols[1].metric("Calibration peaks", int(points.training.sum()))
    cols[2].metric("Median fit R²", f"{fits.R2.median():.3f}")
    cols[3].metric("Median series MAE", f"{fits.MAE_meV.median():.1f} meV")
    st.caption("Each series has equal weight. MAE averages absolute leave-one-solvent-out errors "
               "over calibration peaks with at least three remaining solvents. R² uses the full fit. "
               "These scores assess emission energies, not inferred permittivities.")
    by_solvent, probes, reference = st.tabs(["Solvent errors", "Probe fits", "Data & constants"])
    with by_solvent:
        a, b = st.columns(2)
        inside = a.checkbox("Interpolation only")
        minimum = b.slider("Minimum number of source groups", 1, 10, 3)
        sample = points[~points.extrapolation] if inside else points
        stats = solvent_stats(sample)
        stats = stats[stats.sources >= minimum]
        st.caption("Ranked by median absolute error. Negative errors mean redder emission than predicted. "
                   "Open circles mark extrapolation beyond the training range of 2αₛₜ − αₒₚₜ. "
                   "Filters affect this panel only.")
        if stats.empty:
            st.info("Lower the minimum source count to see more solvents.")
        else:
            chart = go.Figure()
            labels = {s: f"{s}   ·   {n}" for s, n in stats.series.items()}
            for outside, color, label in [(False, TEAL, "Interpolation"), (True, AMBER, "Extrapolation")]:
                subset = sample[sample.solvent.isin(stats.index) & (sample.extrapolation == outside)].dropna(subset=["error_meV"])
                if not subset.empty:
                    chart.add_scatter(x=subset.error_meV, y=subset.solvent.map(labels), mode="markers",
                                      name=label, text=subset.series,
                                      marker=dict(color=color, size=9, opacity=.72,
                                                  symbol="circle-open" if outside else "circle"),
                                      hovertemplate="%{text}<br>%{y}<br>%{x:.1f} meV<extra></extra>")
            chart.add_scatter(x=stats.bias_meV, y=list(labels.values()), mode="markers", name="Signed median",
                              marker=dict(symbol="line-ns", size=16, line=dict(width=3, color="#8492A6")),
                              hovertemplate="%{x:.1f} meV<extra></extra>")
            chart.add_vline(x=0, line_dash="dot", line_color="#8492A6")
            chart.update_yaxes(categoryorder="array", categoryarray=list(labels.values())[::-1])
            chart.update_layout(height=185+34*len(stats), legend=dict(orientation="h", y=1.15),
                                margin=dict(t=65, b=35), xaxis_title="Observed − predicted energy [meV]")
            st.plotly_chart(chart, width="stretch")
            st.caption("Counts beside names are scored series. Series from one article may be correlated. "
                       "A large deviation alone does not establish a solvent effect.")
            st.caption("Solvent reliability S [meV] = |mean − median| + sample SD + |median| "
                       "of signed held-out errors. Lower is better. Shown for ≥3 source groups. "
                       "Use interpolation only to check sensitivity to extrapolation.")
            st.dataframe(stats.round(1), width="stretch")
            _download("Download solvent statistics", stats.reset_index(), "solvent_errors.csv")
    with probes:
        st.caption(GUIDE)
        st.write(" · ".join(f"{key} — {value}" for key, value in fits.reliability.value_counts().items()))
        series = st.selectbox("Emission series", fits.series, index=list(fits.series).index("D03 · 1-Mes")
                              if "D03 · 1-Mes" in fits.series.values else 0)
        row = fits[fits.series == series].iloc[0]
        part = points[points.series == series].sort_values("x")
        st.markdown(" · ".join(f"[{doi}](https://doi.org/{doi})" for doi in row.source.split(",")))
        st.write(f"E_vac = {row.E_vac:.3f} eV   ·   χ = {row.chi:.3f} eV   ·   R² = {row.R2:.3f}   ·   MAE = {row.MAE_meV:.1f} meV")
        st.markdown(f"**{row.reliability}**" + (f" · Q² = {row.Q2:.3f}" if row.Q2 == row.Q2 else ""))
        fig = go.Figure()
        fig.add_scatter(x=part.x, y=row.E_vac-row.chi*part.x, mode="lines", name="Fit", line_color="#8492A6")
        for train, color, name in [(True, TEAL, "Calibration"), (False, AMBER, "Test only")]:
            sub = part[part.training == train]
            if not sub.empty:
                fig.add_scatter(x=sub.x, y=sub.energy, mode="markers+text", text=sub.Solvent,
                                textposition="top center", marker=dict(color=color, size=10), name=name)
        fig.update_layout(xaxis_title="2αₛₜ − αₒₚₜ", yaxis_title="Emission energy [eV]", height=390)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(part[["solvent", "peak", "unit", "epsilon", "nr", "residual_meV", "error_meV", "extrapolation"]].round(5), width="stretch")
        st.caption("Residual uses the fitted line. Error uses the prediction with that solvent withheld.")
        st.dataframe(fits.round(4), width="stretch", hide_index=True)
        _download("Download all fits", fits, "probe_fits.csv")
        _download("Download all predictions", points, "predictions.csv")
    with reference:
        st.markdown("**Literature defaults** · [Minnesota Solvent Descriptor Database]"
                    "(https://comp.chem.umn.edu/solvation/mnsddb.pdf), ε at 298 K and nᴅ at 293 K "
                    "(nominal). Triacetin uses Dean’s Handbook and a representative nᴅ at 293 K; see the CSV for 1,2-propanediol and 2-methyltetrahydrofuran sources.")
        ref = solvents()
        _download("Download references and aliases", ref, "constants.csv")
        st.dataframe(ref, hide_index=True, width="stretch")
        _download("Download calibration template", ref[["Solvent", "epsilon", "nr"]].assign(Probe=""), "solvents.csv")
        st.markdown("**Published measurements**  \nAdapted from [L. E. de Sousa, DTU (2026)](https://doi.org/10.11583/DTU.30762743.v1) "
                    "under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). "
                    "[Method paper](https://doi.org/10.1021/acs.jpclett.5c03806).")
        st.caption("The DTU deposit contains 38 series. Repeated probe labels are kept separate. "
                   "Blank ε identifies targets outside calibration. Source IDs refer to the original files.")
        st.markdown("Nile Red from [Samsonova et al.](https://doi.org/10.1134/S0030400X14010196). "
                    "DMPA is archived only pending solvent identification. Protic solvents can "
                    "introduce specific interactions. Use the test-only selector to assess them.")
        st.caption("L01–L13 record additional literature series. Open Probe fits for DOI links. "
                   "See exclude_reason for ambiguous bands and mixtures.")
        st.dataframe(raw.astype({"source_table": "string", "plqy_percent_reported": "string"}), hide_index=True, width="stretch")
        _download("Download published peaks", raw, "published.csv")
