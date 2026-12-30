from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from autoclave_simulator import MODEL_HISTORY, kinetics


def autoclave_app(page="pages/100_CO2_autoclaveSimulator.py"):
    entrypoint = Path(__file__).resolve().parents[1] / "welcome.py"
    return AppTest.from_file(str(entrypoint), default_timeout=60).run().switch_page(page)


class AutoclavePageTests(unittest.TestCase):
    def test_legacy_bookmark_opens_the_stable_simulator(self):
        app = autoclave_app("pages/100_CO2_mechanisticModel.py").run()
        self.assertFalse(app.exception or app.error)
        self.assertFalse(app.session_state["experimental_mode"])
        self.assertEqual(app.title[0].value, "🧪 Autoclave Simulator")
        self.assertFalse(any("mechanistic" in text.value.lower() for text in app.markdown))

    def test_warm_deployment_refreshes_missing_exports_and_rejects_old_results(self):
        self.addCleanup(sys.modules.__setitem__, kinetics.__name__, kinetics)
        for missing in ('ORGANIC_FEEDS', 'TRACER_FEEDS', 'OPTIONAL_FEEDS', 'PASSIVATING_PROFILE', 'OXYGEN_PROFILE'):
            with self.subTest(missing=missing):
                stale = ModuleType(kinetics.__name__)
                vars(stale).update(vars(kinetics))
                delattr(stale, missing)
                stale.AutoclaveExperiment = SimpleNamespace
                sys.modules[kinetics.__name__] = stale
                model = SimpleNamespace()
                if missing == 'OXYGEN_PROFILE':
                    model.passivating = False
                app = autoclave_app()
                app.session_state['co2mm_autoclave'] = stale.AutoclaveExperiment(exp=SimpleNamespace(model=model))
                app.run()
                self.assertFalse(app.exception or app.error)
                self.assertIn('Methanol (MeOH)', app.multiselect(key='co2mm_components').options)
                self.assertNotIn('co2mm_autoclave', app.session_state)
                self.assertTrue(any('Run the simulation again' in w.value for w in app.warning))

    def test_web_runs_ignore_previous_profile_selections(self):
        app = autoclave_app()
        app.session_state['co2mm_passivating'] = True
        app.session_state['co2mm_oxygen_response'] = True
        app.run()
        self.assertFalse(any(w.key in ('co2mm_passivating', 'co2mm_oxygen_response') for w in app.checkbox))
        history = next(panel for panel in app.expander if panel.label == 'Version History')
        self.assertNotIn('passivating steel', history.markdown[0].value.lower())
        self.assertNotIn('O₂ response', history.markdown[0].value)
        model = kinetics.CO2ImpurityKineticsModel

        def flash(reactor, temperature, pressure):
            reactor.thermodynamic_backend = 'test flash'
            return 20., 'liquid', dict.fromkeys(model.SPECIES, 1.)

        with patch.object(model, '_calculate_srk_fugacities', flash):
            for material in ('carbon_steel', 'inert'):
                next(s for s in app.selectbox if s.label == 'Material').select(material).run()
                next(b for b in app.button if 'Run simulation' in b.label).click().run()
                self.assertFalse(app.exception or app.error)
                reactor = app.session_state['co2mm_autoclave']
                self.assertEqual(reactor.material, material)
                self.assertFalse(reactor.exp.model.passivating)
                self.assertFalse(reactor.exp.model.oxygen_response)

    def test_previous_experimental_runs_are_not_displayed_as_reference_results(self):
        app = autoclave_app().run()
        model = kinetics.CO2ImpurityKineticsModel

        def flash(reactor, temperature, pressure):
            reactor.thermodynamic_backend = 'test flash'
            return 20., 'liquid', dict.fromkeys(model.SPECIES, 1.)

        with patch.object(model, '_calculate_srk_fugacities', flash):
            for profile in (kinetics.PASSIVATING_PROFILE, kinetics.OXYGEN_PROFILE):
                reactor = kinetics.AutoclaveExperiment(330., 50., 6.5, 5., 100., calibrated_profile=profile)
                app.session_state['co2mm_autoclave'] = reactor.set_phases([(0., {})], 1.).run()
                app.run()
                self.assertFalse(app.exception or app.error)
                self.assertNotIn('co2mm_autoclave', app.session_state)
                self.assertTrue(any('Run the simulation again' in w.value for w in app.warning))

    def test_optional_components_start_hidden_and_only_selected_columns_are_added(self):
        app = autoclave_app().run()
        picker = app.multiselect(key='co2mm_components')
        self.assertEqual(picker.value, [])
        base = list(app.dataframe[0].value.columns)
        self.assertEqual(base[4:], ['H2O (ppm)', 'H2S (ppm)', 'SO2 (ppm)', 'NO2 (ppm)',
                                    'O2 (ppm)', 'NO (ppm)', 'Label'])
        picker.select('TEG').run()
        self.assertEqual(list(app.dataframe[0].value.columns), base + ['TEG (ppm)'])
        app.text_area(key='co2mm_paste_area').set_value(
            '0\t30\t4\t50\t10\t0\t0\t4\t0\t0\tBase\t7')
        app.button(key='co2mm_load_paste').click().run()
        app.session_state['co2mm_feed_editor'] = {
            'edited_rows': {0: {'TEG (ppm)': 6.5}}, 'added_rows': [], 'deleted_rows': [],
        }
        app.run()
        app.multiselect(key='co2mm_components').select('MeOH').run()
        app.button(key='co2mm_add_row').click().run()
        table = app.dataframe[0].value
        self.assertEqual(list(table.columns), base + ['MeOH (ppm)', 'TEG (ppm)'])
        self.assertEqual(table['TEG (ppm)'].tolist(), [6.5, 0.])
        self.assertEqual(table['MeOH (ppm)'].tolist(), [0., 0.])
        self.assertFalse(app.exception or app.error)

    def test_repeated_full_width_paste_keeps_the_original_component_order(self):
        app = autoclave_app().run()
        for dose in (7., 9.):
            app.text_area(key='co2mm_paste_area').set_value(
                '0\t30\t4\t50\t10\t0\t0\t4\t0\t0\tBase\t0\n'
                f'2\t30\t4\t50\t10\t0\t0\t4\t0\t0\tDose\t0\t{dose}\t0\t0\t0\t0\t0')
            app.button(key='co2mm_load_paste').click().run()
            self.assertFalse(app.exception or app.error)
            self.assertEqual(app.multiselect(key='co2mm_components').value, ['TEG'])
            self.assertEqual(app.dataframe[0].value['TEG (ppm)'].tolist(), [0., dose])

    def test_tracer_columns_reach_outlet_and_can_be_removed_independently(self):
        app = autoclave_app().run()
        app.text_area(key='co2mm_paste_area').set_value(
            '0\t30\t4\t50\t0\t0\t0\t0\t0\t0\tDose\t0\t0\t0\t0\t0\t0\t0\t12\t3')
        app.button(key='co2mm_load_paste').click().run()
        self.assertEqual(app.multiselect(key='co2mm_components').value, ['CO', 'COS'])
        model = kinetics.CO2ImpurityKineticsModel

        def flash(reactor, temperature, pressure):
            reactor.thermodynamic_backend = 'test flash'
            return 12., 'liquid', dict.fromkeys(model.SPECIES, 1.)

        with patch.object(model, '_calculate_srk_fugacities', flash):
            next(b for b in app.button if 'Run simulation' in b.label).click().run()
        self.assertFalse(app.exception or app.error)
        run = app.session_state['co2mm_autoclave']
        self.assertAlmostEqual(run.ppm['CO'][-1], 12., places=5)
        self.assertAlmostEqual(run.ppm['COS'][-1], 3., places=5)
        self.assertTrue(any({'CO', 'COS'} <= set(table.value.columns) for table in app.dataframe))
        app.multiselect(key='co2mm_components').unselect('CO').run()
        self.assertNotIn('CO (ppm)', app.dataframe[0].value.columns)
        app.multiselect(key='co2mm_components').select('CO').run()
        self.assertEqual(app.dataframe[0].value['CO (ppm)'].tolist(), [0.])
        self.assertEqual(app.dataframe[0].value['COS (ppm)'].tolist(), [3.])

    def test_organic_columns_follow_old_excel_label_and_reach_solver(self):
        app = autoclave_app().run()
        app.text_area(key='co2mm_paste_area').set_value(
            '0\t30\t4\t50\t10\t0\t0\t4\t0\t0\tBase\n'
            '2\t30\t4\t50\t10\t0\t0\t4\t0\t0\tDose\t5')
        app.button(key='co2mm_load_paste').click().run()
        self.assertEqual(app.multiselect(key='co2mm_components').value, ['MeOH'])
        self.assertEqual(app.dataframe[0].value.columns[-1], 'MeOH (ppm)')
        model = kinetics.CO2ImpurityKineticsModel

        def flash(reactor, temperature, pressure):
            reactor.thermodynamic_backend = 'test flash'
            return 1.5, 'gas', dict.fromkeys(model.SPECIES, 1.)

        with patch.object(model, '_calculate_srk_fugacities', flash):
            next(b for b in app.button if 'Run simulation' in b.label).click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        a = app.session_state['co2mm_autoclave']
        self.assertEqual([(label, f['MeOH']) for label, f in a.phases], [('Base', 0.), ('Dose', 5.)])
        self.assertGreater(a.ppm['MeONx'][-1], 0.)
        next(w for w in app.number_input if 'analyser contact area' in w.label).set_value(100.).run()
        self.assertFalse(app.exception)
        self.assertTrue(any({'H2S_analyser', 'H2O_analyser'} <= set(table.value.columns)
                            for table in app.dataframe))
        app.multiselect(key='co2mm_components').unselect('MeOH').run()
        self.assertNotIn('MeOH (ppm)', app.dataframe[0].value.columns)
        with patch.object(model, '_calculate_srk_fugacities', flash):
            next(b for b in app.button if 'Run simulation' in b.label).click().run()
        self.assertFalse(app.exception or app.error)
        reactor = app.session_state['co2mm_autoclave']
        self.assertIsNone(reactor.exp.model.organic_stoich)
        self.assertEqual([f['NO2'] for _, f in reactor.phases], [4., 4.])

    def test_default_coupon_and_edited_final_duration_reach_the_reactor(self):
        app = autoclave_app().run()
        header = next(block.value for block in app.main.markdown if kinetics.MODEL_LABEL in block.value)
        history = next(panel for panel in app.expander if panel.label == 'Version History')
        rows = [line.split('|') for line in history.markdown[0].value.splitlines()[2:]]
        self.assertEqual(tuple(tuple(cell.strip() for cell in row[1:-1]) for row in rows), MODEL_HISTORY)
        self.assertIn(f"Last updated: **{rows[0][1].strip()}**", header)
        self.assertEqual(rows[0][2].strip(), kinetics.MODEL_VERSION)
        versions = []
        for row in rows:
            version = row[2].strip()
            self.assertRegex(version, r'^\d+\.\d+\.\d+$')
            versions.append(tuple(map(int, version.split('.'))))
        self.assertEqual(versions, sorted(set(versions), reverse=True))
        app.button(key='co2mm_add_row').click().run()
        duration = next(w for w in app.number_input if w.label == 'Final phase duration [h]')
        self.assertEqual(duration.value, 100.)
        duration.set_value(50.).run()
        model = kinetics.CO2ImpurityKineticsModel

        def flash(reactor, temperature, pressure):
            reactor.thermodynamic_backend = 'test flash'
            return 24., 'liquid', dict.fromkeys(model.SPECIES, 1.)

        with patch.object(model, '_calculate_srk_fugacities', flash):
            next(b for b in app.button if 'Run simulation' in b.label).click().run()

        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        reactor = app.session_state['co2mm_autoclave']
        self.assertEqual(reactor.material, 'carbon_steel')
        self.assertFalse(reactor.exp.model.passivating)
        self.assertAlmostEqual(reactor.exp.model.wall_area_m2, 2 * np.pi * 0.0125 * (0.0125 + 0.003))
        self.assertEqual(reactor.phase_bounds, [(0., 100.), (100., 150.)])
        self.assertEqual((reactor.pressure_bar, reactor.temp_C, reactor.mass_flow_g_h), (15., -29., 50.))
        self.assertFalse(np.any(reactor.ppm['H2SO4']))
