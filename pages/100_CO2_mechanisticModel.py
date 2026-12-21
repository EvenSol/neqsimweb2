"""
CO₂ Autoclave Exposure Simulator (AES) — Streamlit Page
================================================
.
"""

import math
import re
from pathlib import Path
from types import SimpleNamespace

import altair as alt
import pandas as pd
import streamlit as st

from process_chat.runtime_imports import import_local_symbols
from theme import apply_theme

_co2_kinetics = SimpleNamespace(**import_local_symbols(
    'pages.neqsim_co2_kinetics',
    ('AutoclaveExperiment', 'MODEL_LABEL', 'MODEL_VERSION', 'ORGANIC_FEEDS',
     'ORGANIC_SPECIES', 'PASSIVATING_PROFILE', 'OXYGEN_PROFILE'),
    project_root=Path(__file__).resolve().parents[1],
))
AutoclaveExperiment = _co2_kinetics.AutoclaveExperiment

st.set_page_config(
    page_title="CO₂ Autoclave Exposure Simulator (AES)",
    page_icon='images/neqsimlogocircleflat.png',
    layout="wide",
)
apply_theme()

FEED_SPECIES = ('H2O', 'H2S', 'SO2', 'NO2', 'O2', 'NO')
ORGANIC_FEEDS = _co2_kinetics.ORGANIC_FEEDS
ORGANIC_NAMES = {
    'MeOH': 'Methanol', 'TEG': 'Triethylene glycol', 'CH3CHO': 'Acetaldehyde',
    'C4H6O': 'Crotonaldehyde', 'HCOOH': 'Formic acid', 'HCHO': 'Formaldehyde',
    'CH3COOH': 'Acetic acid',
}
MATERIALS = ('carbon_steel', 'magnetite', 'stainless_steel', 'inert')
DEFAULT_FINAL_PHASE_HOURS = 100.0
MODEL_UPDATED = '19 December 2026'


def _numeric_column_config(df: pd.DataFrame, fmt: str = "%.4g") -> dict:
    """Compact display format for every float column (avoids raw floats like
    0.00000000000000000000006 by switching to scientific notation when needed)."""
    return {
        col: st.column_config.NumberColumn(col, format=fmt)
        for col, dtype in df.dtypes.items() if pd.api.types.is_float_dtype(dtype)
    }

st.title("🧪 CO₂ Autoclave Exposure Simulator (AES)")
st.markdown(f"**{_co2_kinetics.MODEL_LABEL}** · Last updated: **{MODEL_UPDATED}**")
st.markdown("""
Mechanistic CSTR simulator for trace-impurity reaction chemistry and wall corrosion
in CO2 streams, built on NeqSim thermodynamics (SRK EoS). Define the reactor/coupon
geometry, build a feed schedule (pressure, temperature, mass flow and impurity
concentrations vs. time), then run the simulation to view species trajectories,
reaction-rate rankings, corrosion rates and wash-water chemistry.
""")

with st.expander("ℹ️ About this model"):
    st.markdown("""
The reactor is modeled as a CSTR fed with CO2 plus trace impurities
(H2S, SO2, NO2, NO, O2, H2O) and optional trace organics. Each row of the **feed schedule** below defines a new
phase that starts at the given time and runs until the next row's start time (the
last phase runs for **Final phase duration**). Whenever pressure/temperature change
between phases, the SRK flash is re-evaluated, updating molar density, fugacity
coefficients and residence time.

The carbon-steel profile includes fitted surface and film kinetics. These
predictions are for **screening purposes only**, not qualified design data.
Each chart shows the model version in the upper-right corner.
""")

with st.expander("Version History"):
    st.markdown(f"""
| Date | Version | Modelling changes |
| --- | --- | --- |
| {MODEL_UPDATED} | {_co2_kinetics.MODEL_VERSION} | Updated experimental passivating steel: oxide limits direct NO₂ attack in dilute CO₂. Density, sulfide loading and hydration change NO recycling and the split between SO₂ and sulfate. Warm dense CO₂ promotes NO₂ reduction on lightly hydrated steel. |
| 19 December 2026 | 2.8.0 | Updated experimental passivating steel: NO competes for cold, hydrated sites, limiting ammonia formation and direct NO₂ reduction on iron. Slow film exchange favours sulfide oxidation to SO₂ and NO. |
| 19 December 2026 | 2.7.0 | Updated experimental O₂ response: limit NO reduction on cold steel, favour partial sulfide oxidation in oxygen-poor films, and revise competition by sulfide and glycol. Reference kinetics remain the default. |
| 19 December 2026 | 2.6.0 | Added an experimental O₂ response for carbon steel: mixed sulfide and NO₂ activation in dilute CO₂ and slower redox chemistry on cold, unconditioned films. Reference kinetics remain the default. |
| 19 December 2026 | 2.5.0 | Added optional passivating steel: accumulated oxide limits O₂ uptake, with saturating NO₂ promotion and separate strong-acid activation. Reference kinetics remain the default. |
| 18 December 2026 | 2.4.0 | Added an apparent wet-steel route from H₂S, NO₂ and O₂ to SO₂, NO and water, with SO₂ competition for NO oxidation. |
| 18 December 2026 | 2.3.0 | Added a retained ammonium bisulfate equivalent on carbon steel, competing for mobile and bound NO₂. Updated wet-film NO oxidation and recovery of unbound sulfate. |
| 18 December 2026 | 2.2.1 | Replaced the dense-phase water threshold for NO recycling with gradual wet-film competition between H₂S conversion and oxidative NO₂ uptake on carbon steel. |
| 18 December 2026 | 2.2.0 | Added finite NO₂ storage, sulfide reduction of bound NO₂ and competition for NO oxidation sites. Included optional H₂S analyser delay and disconnected feed setpoints during closed holds. |
| 18 December 2026 | 2.1.1 | Added competing NO-forming oxidation of methanol and glycol. Updated carbon-steel rinse recovery for oxidant exposure, cold films and salt retention. |
| 18 December 2026 | 2.1.0 | Added optional organic feeds, apparent NO₂ reactions and an impurity carbon balance for autoclave runs. |
| 18 December 2026 | 2.0.1 | Changed the default final phase duration to {DEFAULT_FINAL_PHASE_HOURS:g} hours. The duration remains editable. |
| 17 December 2026 | 2.0.0 | Updated carbon-steel oxygen uptake, nitrogen and sulfur reactions, and water retention in surface films. Added optional analyser response and rinse-ion recovery estimates. |
| 16 October 2026 | 1.2.0 | Set the reactive coupon area to zero for inert and stainless-steel selections. |
| 15 September 2026 | 1.1.0 | Integrated the reaction model with phase-by-phase mass balances, corrosion rates and wash-water chemistry. |
| 4 September 2026 | 1.0.0 | Introduced the stirred-tank simulator with configurable reactor geometry and time-dependent impurity feeds. |
""")

st.divider()

st.subheader("1️⃣ Reactor & coupon geometry")

st.caption("Flow rate, pressure and temperature are set per phase in the feed schedule table below, "
           "not here.")
geom_col1, geom_col2, geom_col3 = st.columns(3)
with geom_col1:
    volume_ml = st.number_input("Volume [mL]", min_value=1.0, value=330.0, step=10.0)
with geom_col2:
    diameter_cm = st.number_input("Inner diameter [cm]", min_value=0.1, value=6.5, step=0.1)
    material = st.selectbox("Material", MATERIALS, index=MATERIALS.index('carbon_steel'))
with geom_col3:
    coupon_diameter_cm = st.number_input("Coupon diameter [cm]", min_value=0.0, value=2.5, step=0.5)
    coupon_thickness_mm = st.number_input("Coupon thickness [mm]", min_value=0.0, value=3.0, step=0.5)

passivating = material == 'carbon_steel' and st.checkbox(
    "Passivating steel (experimental)", key='co2mm_passivating',
    help="Retained oxide limits O₂ attack and screens NO₂ reduction in dilute CO₂. "
         "Empirical density and film effects change NO, H₂S and SO₂ conversion. This option can underpredict O₂ consumption.")
profile = 'carbon_steel_wet_co2'
if passivating:
    profile = _co2_kinetics.PASSIVATING_PROFILE
elif material == 'carbon_steel' and st.checkbox(
        "O₂ response (experimental)", key='co2mm_oxygen_response',
        help="Tests dilute CO₂ activation, cold-film sulfur and nitrogen reactions, and stronger glycol competition. "
             "Compare with the default using the same schedule. Not combined with passivating steel."):
    profile = _co2_kinetics.OXYGEN_PROFILE

st.subheader("2️⃣ Feed schedule")
st.caption("The vessel starts with pure CO₂ at the first row's pressure and temperature. "
           "Enter feed concentrations in ppm-mol; zero means no dosing.")

if 'co2mm_imported_components' in st.session_state:
    st.session_state.co2mm_components = st.session_state.pop('co2mm_imported_components')

selected_components = st.multiselect(
    "Optional feed components", ORGANIC_FEEDS, key='co2mm_components',
    format_func=lambda sp: f"{ORGANIC_NAMES[sp]} ({sp})",
    placeholder="Add a component, e.g. methanol",
    help="Selected components appear after Label. Removing a component clears its feed values.",
)
active_organics = tuple(sp for sp in ORGANIC_FEEDS if sp in selected_components)
BASE_COLUMNS = (
    ['Start (h)', 'Pressure (bar)', 'Temperature (C)', 'Mass flow (g/h)']
    + [f'{sp} (ppm)' for sp in FEED_SPECIES] + ['Label']
)
FEED_COLUMNS = BASE_COLUMNS + [f'{sp} (ppm)' for sp in active_organics]

DEFAULT_FEED = {
    'Start (h)': 0.0, 'Pressure (bar)': 15.0, 'Temperature (C)': -29.0, 'Mass flow (g/h)': 50.0,
    **{f'{sp} (ppm)': 0.0 for sp in FEED_SPECIES}, 'Label': '',
    **{f'{sp} (ppm)': 0.0 for sp in active_organics},
}

if 'co2mm_feed_df' not in st.session_state:
    st.session_state.co2mm_feed_df = pd.DataFrame([DEFAULT_FEED])
elif list(st.session_state.co2mm_feed_df.columns) != FEED_COLUMNS:
    # The editor keeps cell edits separate from its input until the schema changes.
    edited = st.session_state.get('co2mm_edited_feed_df', st.session_state.co2mm_feed_df)
    st.session_state.co2mm_feed_df = edited.reindex(columns=FEED_COLUMNS, fill_value=0.0)

final_duration = st.number_input(
    "Final phase duration [h]", min_value=0.01, value=DEFAULT_FINAL_PHASE_HOURS, step=1.0,
    help="Added to the last phase start time to determine when the simulation ends.",
)

with st.expander("📋 Paste from Excel (replaces the whole table)"):
    st.caption("Paste in table order: " + ", ".join(FEED_COLUMNS) + ". Header rows are skipped.")
    st.caption("For wider ranges, use the standard order after Label: " + ", ".join(ORGANIC_FEEDS)
               + ". Nonzero doses add their components to the table.")
    pasted_text = st.text_area("Pasted range", key='co2mm_paste_area', height=120,
                                placeholder="0\t15\t-29\t50\t25\t0.5\t2\t1\t8\t0\tExample")
    if st.button("Load pasted data", key='co2mm_load_paste'):
        data_rows = []
        skipped_header_lines = 0
        for line_number, line in enumerate(pasted_text.splitlines(), 1):
            line = line.strip(' ')
            if not line.strip():
                continue
            if '\t' in line:
                cells = line.split('\t')
            elif ',' in line:
                cells = line.split(',')
            else:
                cells = re.split(r'\s{2,}|\s+', line)
            numeric_ok = True
            numeric_values = {}
            for i, col in enumerate(FEED_COLUMNS[:4]):
                raw = cells[i].strip() if i < len(cells) else ''
                try:
                    numeric_values[col] = float(raw.replace(',', '.'))
                except ValueError:
                    numeric_ok = False
                    break
            if not numeric_ok:
                skipped_header_lines += 1
                continue
            data_rows.append((line_number, numeric_values, cells))

        # Use one layout for the whole paste, even if some rows omit trailing cells.
        paste_columns = FEED_COLUMNS
        if any(len(cells) > len(FEED_COLUMNS) for _, _, cells in data_rows):
            paste_columns = BASE_COLUMNS + [f'{sp} (ppm)' for sp in ORGANIC_FEEDS]
        parsed_rows = []
        for line_number, row, cells in data_rows:
            if len(cells) > len(paste_columns):
                st.error(f"Line {line_number}: too many columns. Check the optional components and column order.")
                st.stop()
            for i, col in enumerate(paste_columns[4:], start=4):
                raw = cells[i].strip() if i < len(cells) else ''
                if col == 'Label':
                    row[col] = raw
                else:
                    try:
                        row[col] = float(raw.replace(',', '.')) if raw else 0.0
                    except ValueError:
                        st.error(f"Line {line_number}: invalid concentration in {col}: {raw!r}.")
                        st.stop()
                    if not math.isfinite(row[col]) or row[col] < 0:
                        st.error(f"Line {line_number}: {col} must be finite and non-negative.")
                        st.stop()
            parsed_rows.append(row)
        if parsed_rows:
            imported = pd.DataFrame(parsed_rows)
            if paste_columns != FEED_COLUMNS:
                enabled = [sp for sp in ORGANIC_FEEDS
                           if sp in active_organics or imported[f'{sp} (ppm)'].gt(0).any()]
                st.session_state.co2mm_imported_components = enabled
                imported = imported[BASE_COLUMNS + [f'{sp} (ppm)' for sp in enabled]]
            st.session_state.co2mm_feed_df = imported
            msg = f"Loaded {len(parsed_rows)} row(s), replacing the table."
            if skipped_header_lines:
                msg += f" Skipped {skipped_header_lines} non-numeric header line(s)."
            st.success(msg)
            st.rerun()
        else:
            st.warning("No numeric data rows detected in the pasted text.")

column_config = {
    'Start (h)': st.column_config.NumberColumn('Start (h)', min_value=0.0, format="%.2f", required=True),
    'Pressure (bar)': st.column_config.NumberColumn('Pressure (bar)', min_value=0.0, format="%.2f",
                                                     default=DEFAULT_FEED['Pressure (bar)']),
    'Temperature (C)': st.column_config.NumberColumn('Temperature (°C)', format="%.2f",
                                                     default=DEFAULT_FEED['Temperature (C)']),
    'Mass flow (g/h)': st.column_config.NumberColumn('Mass flow (g/h)', min_value=0.0, format="%.2f",
                                                      default=DEFAULT_FEED['Mass flow (g/h)']),
    'Label': st.column_config.TextColumn('Label', default=''),
}
for sp in FEED_SPECIES + active_organics:
    column_config[f'{sp} (ppm)'] = st.column_config.NumberColumn(f'{sp} (ppm)', min_value=0.0,
                                                                  format="%.3f", default=0.0)

feed_df = st.data_editor(
    st.session_state.co2mm_feed_df,
    num_rows='dynamic',
    hide_index=True,
    column_config=column_config,
    key='co2mm_feed_editor',
)

_row_defaults = {col: ('' if col == 'Label' else 0.0) for col in FEED_COLUMNS}
feed_df = feed_df.fillna(_row_defaults)
st.session_state.co2mm_edited_feed_df = feed_df

if st.button("➕ Add row", key='co2mm_add_row'):
    new_row = DEFAULT_FEED.copy()
    if not feed_df.empty:
        last = feed_df.loc[feed_df['Start (h)'].idxmax()]
        new_row['Start (h)'] = last['Start (h)'] + final_duration
        for col in FEED_COLUMNS[1:4]:
            new_row[col] = last[col]
    st.session_state.co2mm_feed_df = pd.concat(
        [feed_df, pd.DataFrame([new_row])], ignore_index=True)
    st.rerun()

run_clicked = st.button("▶️ Run simulation", type="primary")


def _build_phases(df: pd.DataFrame):
    rows = df.dropna(subset=['Start (h)'])
    rows = rows[rows['Pressure (bar)'] > 0].sort_values('Start (h)')
    phases = []
    for _, row in rows.iterrows():
        feed = {sp: float(row[f'{sp} (ppm)']) for sp in FEED_SPECIES + active_organics}
        phases.append((float(row['Start (h)']), {
            'pressure_bar': float(row['Pressure (bar)']),
            'temp_C': float(row['Temperature (C)']),
            'mass_flow_g_h': float(row['Mass flow (g/h)']),
            'feed': feed,
            'label': str(row['Label']) if row.get('Label') else None,
        }))
    return phases


if run_clicked:
    phases_feed = _build_phases(feed_df)
    if not phases_feed:
        st.warning("Add at least one feed-schedule row before running.")
    else:
        first = phases_feed[0][1]
        termination_hour = phases_feed[-1][0] + final_duration
        try:
            with st.spinner("Running mechanistic simulation..."):
                autoclave = AutoclaveExperiment(
                    volume_ml=volume_ml,
                    mass_flow_g_h=first['mass_flow_g_h'],
                    diameter_cm=diameter_cm,
                    temp_C=first['temp_C'],
                    pressure_bar=first['pressure_bar'],
                    material=material,
                    calibrated_profile=profile,
                    coupon_diameter_cm=coupon_diameter_cm,
                    coupon_thickness_mm=coupon_thickness_mm,
                )
                autoclave.set_phases(phases_feed, termination_hour=termination_hour).run()
            st.session_state.co2mm_autoclave = autoclave
            st.success(f"Simulation complete (ran to {termination_hour:g} h).")
        except Exception as exc:
            st.error(f"Simulation failed: {exc}")

autoclave = st.session_state.get('co2mm_autoclave')

if autoclave is not None and not isinstance(autoclave, AutoclaveExperiment):
    del st.session_state.co2mm_autoclave
    st.warning("The simulator was updated. Run the simulation again to refresh the results.")
elif autoclave is None:
    st.info("Configure the reactor/feed schedule above and click **Run simulation** to see results.")
else:
    st.divider()
    st.subheader("3️⃣ Results")
    result_model = autoclave.exp.model
    st.caption(f"Last simulation: {result_model.model_label} · {autoclave.material}")
    if result_model.passivating:
        st.warning("Experimental wall model: the oxide inventory is a screening hypothesis, not a "
                   "measured film. Do not use these predictions alone to set impurity limits.")
    if result_model.oxygen_response:
        st.warning("Experimental O₂ response: additional gas-phase oxygen uptake can imply substantial "
                   "iron oxidation. Neither metal loss nor impurity limits are validated by this fit.")
    if autoclave.exp.model.organic_stoich is not None:
        st.info("Experimental organic screening: apparent rates use bulk ppm, not organic fugacities. "
                "Alcohol oxidation to NO and the organic products are hypotheses, not confirmed pathways. "
                "Formic and acetic acids are transported without further reaction. Organic acid "
                "dissociation, separate solvent phases and organic contributions to wash pH, "
                "ion recovery and corrosion are not modelled directly.")

    tab_summary, tab_species, tab_reactions, tab_surface, tab_wash_water, tab_wash_ic = st.tabs([
        "Autoclave summary", "Species vs time", "Reaction rates", "Surface & corrosion",
        "Wash-water pH", "Autoclave wash (IC)",
    ])

    with tab_summary:
        geom = autoclave.exp.model.get_reactor_geometry()
        props = autoclave.exp.model.get_fluid_properties()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Volume [mL]", f"{geom['volume_ml']:.1f}")
        m1.metric("Diameter [cm]", f"{geom['diameter_cm']:.2f}")
        m2.metric("Length [cm]", f"{geom['length_cm']:.2f}")
        m2.metric("Cross-section [cm²]", f"{geom['cross_sectional_area_cm2']:.3f}")
        m3.metric("Density [kg/m³]", f"{props['mass_density_kg_m3']:.2f}")
        m3.metric("Phase", props['phase'].capitalize())
        m4.metric("Residence time [h]", f"{geom['residence_time_hours']:.4f}")
        m4.metric("Mass flow [g/h]", f"{geom['mass_flow_g_h']:.1f}")

        st.markdown("**Full reactor report**")
        st.text(autoclave.get_reactor_report())

    with tab_species:
        values_df = autoclave.get_values()
        area = st.number_input("Effective analyser contact area [cm²]", min_value=0.0, value=0.0,
                               help="Optional H₂O and H₂S analyser response. Use 0 when circuit area is unknown. "
                                    "This is not the coupon area.")
        if area:
            dry = st.checkbox("Initially dry analyser circuit", value=False,
                              help="Select for a pre-dried circuit. Otherwise a subzero start assumes "
                                   "finite residual moisture on slow-exchanging sites.")
            analyser = autoclave.get_outlet_ppm(area, dry_circuit=dry)
            values_df['H2O_analyser'] = analyser['H2O']
            values_df['H2S_analyser'] = analyser['H2S']
            st.caption("Water [ppm-mol] vs hours: reactor and estimated analyser signal. "
                       "Cold conditions slow water exchange. Circuit moisture is not reactor feed. "
                       "H₂S exposure increases water storage. The table also estimates H₂S delay "
                       "using the same circuit area; both signals are empirical. "
                       "The reactant plot below always shows the unfiltered reactor outlet.")
            water_chart = (
                alt.Chart(values_df[['time_hours', 'H2O', 'H2O_analyser']])
                .transform_fold(['H2O', 'H2O_analyser'], as_=['Signal', 'Water'])
                .mark_line()
                .encode(x=alt.X('time_hours:Q', title='Time (h)'),
                        y=alt.Y('Water:Q', title='Water (ppm-mol)'), color='Signal:N',
                        tooltip=['Signal:N', 'time_hours:Q', 'Water:Q'])
                .properties(title=alt.TitleParams(text=result_model.model_label, anchor='end',
                                                  fontSize=13, fontWeight='normal'))
                .interactive()
            )
            st.altair_chart(water_chart)
        st.caption(f"{len(values_df)} time points x {values_df.shape[1] - 1} species")
        fig, _ = autoclave.build_plot('reactant species')
        st.pyplot(fig)
        fig, _ = autoclave.build_plot('reaction products')
        st.pyplot(fig)
        organic = [s for s in _co2_kinetics.ORGANIC_SPECIES if s in values_df and values_df[s].max() > 0]
        if organic:
            st.markdown("**Organic feeds and products in the outlet**")
            st.altair_chart(
                alt.Chart(values_df[['time_hours', *organic]])
                .transform_fold(organic, as_=['Species', 'ppm'])
                .mark_line()
                .encode(x=alt.X('time_hours:Q', title='Time (h)'),
                        y=alt.Y('ppm:Q', title='Outlet (ppm-mol)'), color='Species:N',
                        tooltip=['Species:N', 'time_hours:Q', 'ppm:Q'])
                .properties(title=alt.TitleParams(text=result_model.model_label, anchor='end',
                                                fontSize=13, fontWeight='normal'))
                .interactive()
            )
        st.dataframe(values_df.iloc[::max(len(values_df) // 200, 1)], hide_index=True,
                      column_config=_numeric_column_config(values_df))

    with tab_reactions:
        st.markdown("**Overall reaction-activity ranking**")
        reaction_table = autoclave.get_reaction_table()
        st.dataframe(reaction_table, hide_index=True, column_config=_numeric_column_config(reaction_table))
        st.markdown("**Top reaction pathways per phase**")
        step_reaction_table = autoclave.get_step_reaction_table()
        st.dataframe(step_reaction_table, hide_index=True,
                      column_config=_numeric_column_config(step_reaction_table))
        st.markdown("**Mass balance closure**")
        mass_balance_table = autoclave.get_mass_balance_table()
        st.dataframe(mass_balance_table, hide_index=True,
                      column_config=_numeric_column_config(mass_balance_table))

    with tab_surface:
        surface_df = autoclave.get_surface_data()
        if autoclave.material == 'carbon_steel':
            st.metric("Total iron reacted [mg]", f"{surface_df['Fe_lost_mg'].iloc[-1]:.3f}")
            st.caption("Iron reacted is not the net coupon mass change. Retained products can add mass. "
                       "The O₂ and NO₂ pathways can overestimate iron loss even when the outlet matches.")
        if surface_df['NH4HSO4_umol'].max() > 0:
            st.caption("NH4HSO4_umol tracks retained salt equivalents. The assumed 1:1 ammonium-to-sulfate "
                       "ratio does not identify a solid phase or establish a precipitation threshold.")
        if surface_df['BoundNO2_umol'].max() > 0:
            st.caption("BoundNO2_umol is a fitted inventory of retained NO₂ equivalents, not an "
                       "identified compound. Predictions during isolation and reopening are uncertain.")
        if surface_df['FilmWater_umol'].max() > 0:
            st.caption("FilmWater_umol estimates water retained in the reactor, not the total liquid volume "
                       "or water held in the analyser circuit. The model assumes fresh acid films promote "
                       "NO oxidation and nitrate formation, with limited SO₂ transfer as water accumulates.")
        st.metric("End-of-run corrosion rate [mm/yr]", f"{surface_df['corrosion_rate_mm_yr'].iloc[-1]:.3f}")
        fig, _ = autoclave.build_plot('surface reaction products')
        st.pyplot(fig)
        fig, _ = autoclave.build_plot('corrosion rate')
        st.pyplot(fig)
        st.dataframe(surface_df.iloc[::max(len(surface_df) // 200, 1)], hide_index=True,
                      column_config=_numeric_column_config(surface_df))

    with tab_wash_water:
        water_mass_g = st.number_input("Wash water mass [g]", min_value=1.0, value=500.0, step=10.0,
                                        key='co2mm_water_mass')
        wash_df = autoclave.get_wash_water_pH_table(water_mass_g=water_mass_g)
        fig, _ = autoclave.build_plot('wash water pH', water_mass_g=water_mass_g)
        st.pyplot(fig)
        st.dataframe(wash_df.iloc[::max(len(wash_df) // 200, 1)], hide_index=True,
                      column_config=_numeric_column_config(wash_df))

    with tab_wash_ic:
        wash_mass_g = st.number_input("Autoclave wash mass [g]", min_value=1.0, value=30.0, step=5.0,
                                       key='co2mm_wash_mass')
        steel = autoclave.material == 'carbon_steel' and autoclave.exp.model.wall_area_m2 > 0
        recovery = steel and st.checkbox("Estimate recovered rinse ions", value=True)
        st.caption("Empirical carbon-steel recovery, not a liquid inventory. Retained bisulfate is assumed "
                   "to dissolve completely. Salt coverage reduces recovery of weakly held sulfate."
                   if recovery else "Cumulative formation equivalents, not measured rinse recovery.")
        wash_ic_df = autoclave.get_autoclave_wash_table(wash_mass_g=wash_mass_g, recovery=recovery)
        st.dataframe(wash_ic_df.iloc[::max(len(wash_ic_df) // 200, 1)], hide_index=True,
                      column_config=_numeric_column_config(wash_ic_df))
        st.markdown("**End-of-run IC-style summary**")
        wash_summary = autoclave.get_autoclave_wash_summary(wash_mass_g=wash_mass_g, recovery=recovery)
        st.dataframe(wash_summary, column_config=_numeric_column_config(wash_summary))
