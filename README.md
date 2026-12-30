![NeqSim Logo](https://github.com/equinor/neqsim/blob/master/docs/wiki/neqsimlogocircleflatsmall.png)

# NeqSim Web application
The NeqSim Web project is a web user interface for the [neqsim process simulator](https://equinor.github.io/neqsimhome/).

The application is in initial development and is using the [streamlit framework](https://streamlit.io/).

The application is hosted by streamlit and can be tested at [neqsim web app link](https://neqsim.streamlit.app/).

## Installation and Java runtime

Install the Python dependencies and start the app from the repository root:

```bash
python -m pip install -r requirements.txt
streamlit run welcome.py
```

`requirements.txt` includes `jdk4py==21.0.8.2`, which bundles the Java 21 runtime
needed by NeqSim. The entry point configures `JAVA_HOME` before any page can
import NeqSim and start JPype. An explicitly configured `JAVA_HOME` is respected;
it must point to a compatible Java 17+ installation. The existing XStream
module-access options remain configured before JVM startup.

Streamlit Community Cloud no longer needs a `packages.txt` file to install
`default-jre` through APT. This avoids the deployment failure reported on
September 8, 2026, when the platform's `bullseye-security` repository metadata
had expired before the Python application could start. Keep `packages.txt`
absent unless a future feature requires an additional OS package; changing the
Java package name or adding code in a page cannot repair that earlier APT step.

After deploying this dependency change, use **Manage app → Reboot app** if the
failed instance does not rebuild automatically. The deployment log should show
Python dependency installation including `jdk4py`, followed by app startup.

To check Java discovery, a native TP flash, and process save/load locally:

```bash
PYTHONPATH=. python tests/test_java_runtime.py -v
```

## Autoclave Simulator

This repository owns the [Autoclave Simulator](https://neqsim.streamlit.app/CO2_autoclaveSimulator)
page. Existing bookmarks redirect to this address. Streamlit 1.55 or newer
keeps the legacy route out of the sidebar. The engine, model version, release
history and engine tests live in
[AutoclaveSimulator](https://github.com/equinor/AutoclaveSimulator).
`requirements.txt` installs a tagged engine release. Publish the new engine
tag before changing that pin, then restart Streamlit after upgrading.

Select carbon monoxide (CO) or carbonyl sulfide (COS) under **Optional feed
components** to track nonreacting tracers. Both are off by default. In a
full-width spreadsheet paste, append CO and COS after the seven organic feeds.

For local development, check out both repositories side by side. From the
NeqSim Web root, install the editable engine **instead of** the tagged release:

```powershell
python -m pip install -r requirements-base.txt -e ..\AutoclaveSimulator
python -m unittest discover -s tests -p "test_autoclave_page.py"
```

## Stable and experimental modes

The app starts in **normal mode**, with these stable tools in the sidebar:

- TP Flash
- Phase Envelope
- Gas Hydrate
- Hydrogen
- EOS-CG
- Compressor Performance
- GERG-2008
- Water Dew Point
- LNGageing
- Property Generator
- Helium
- [Autoclave Simulator](https://neqsim.streamlit.app/CO2_autoclaveSimulator)

Direct links to these tools open in normal mode without enabling Experimental
mode. The NeqSim Studio card is hidden from the front page in normal mode.

Enable **Experimental mode** with the toggle directly below the sidebar menu to
register and show the wider set of developing models and interfaces, including
NeqSim Studio. The selection is retained in Streamlit session state while the
user moves between pages. New sessions start in normal mode unless opened through
an experimental page's direct URL, such as
[Process Chat](https://neqsim.streamlit.app/Process_Chat).
These links automatically enable Experimental mode before routing to the page;
no query parameter or prior visit to the home page is needed. The toggle can
still be turned off afterward.

If a running Streamlit Cloud instance reports an import error immediately after
an update, **Manage app → Reboot app** restarts its Python process and clears
modules retained from the previous version. Refreshing the browser alone does
not restart that process. Direct-link routing is isolated from the older
navigation module to remain compatible during this update.

## Pipeline Hydraulics

The **Pipeline** page provides two native NeqSim calculation paths:

- **Steady-State (Beggs-Brill)** uses `PipeBeggsAndBrills` for liquid
  holdup, flow regime, friction, hydrostatic pressure change, thermodynamics,
  and optional specified-U heat transfer. The app solves inlet pressure to
  match the requested outlet pressure and reports NeqSim's native increment
  profiles.
- **Dynamic Simulation (Two-Fluid Model)** uses `TwoFluidPipe` for separate
  gas and liquid conservation equations, terrain, heat transfer, flow-regime
  transitions, and optional slug tracking. A converged native steady state is
  used to initialize the transient calculation.

Both paths use the same normalized fluid table. The page starts with a lean
natural-gas preset and also provides a two-phase gas-condensate regression
fluid and a blank custom fluid. SRK is the explicit default thermodynamic
model; PR, CPA, and NeqSim automatic model selection are available in the
sidebar. Standard gas rate is interpreted at 1.01325 bara and 15 °C; actual
volume rate uses the entered pressure and temperature. Pressures are absolute
unless a result is explicitly labelled as a pressure drop.

Terrain distances must be strictly increasing. The dynamic page shifts the
first distance to zero and interpolates absolute elevations at the native
two-fluid section centres. Zero mass flow is rejected before the Java model is
called. Results are intended for engineering screening and require model
validity, discretization, and time-step sensitivity checks before project use.

## Process Flowsheet Studio

Process Flowsheet Studio builds and solves reusable steady-state NeqSim cases
from shared fluid packages, independent inlet streams, unit operations, and
explicit material or energy connections.

Enable an equipment design basis in a pump, two-sided heat exchanger, valve,
or pipeline to compare its solved operating point with explicit capacities.
The **Workbook · Design** view reports operating value, capacity, margin,
utilization, status, and engineering unit in a normalized table. Pipeline rows
also identify the critical native velocity-profile segment and length when the
NeqSim unit exposes that profile.

The downloadable engineering workbook contains the same review-ready data in
the **Equipment Design** worksheet together with streams, equipment,
constraints, convergence, and conservation evidence. These results support
screening and engineering studies; they are not design certification.

Schema v4 adds execution-neutral **subflowsheets** on top of the authoritative
flat process graph. A subflowsheet owns a non-overlapping set of units and
declares every material or energy port used where a connection crosses its
boundary. Terminal product ports may also be exposed explicitly. Studio
validates these contracts during import, draft history, execution planning,
and solve readiness; the draft diagram renders each group as a labeled dashed
container and lists its boundary-port mappings. Schema-v1–v3 cases migrate to
v4 with an empty subflowsheet list, so existing calculations remain unchanged.

Studio runs each native flowsheet build, convergence pass, mixer-energy
closure, design rerun, and final solve within one 180-second execution budget.
Workers that exceed the budget are interrupted or abandoned after a bounded
cancellation wait, and failed or timed-out native models are discarded instead
of being published as solved results. Timeout classification survives normal
Streamlit reruns while the last trustworthy result stays hidden.

The current UniSim-parity assessment and production-readiness gaps are tracked
in [docs/process_flowsheet_unisim_parity.md](docs/process_flowsheet_unisim_parity.md).
