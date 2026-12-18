from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest


class AutoclavePageTests(unittest.TestCase):
    def test_default_coupon_and_edited_final_duration_reach_the_reactor(self):
        page = Path(__file__).resolve().parents[1] / "pages" / "100_CO2_mechanisticModel.py"
        app = AppTest.from_file(str(page), default_timeout=60).run()
        kinetics = sys.modules['neqsim_co2_kinetics']
        header = next(block.value for block in app.main.markdown if kinetics.MODEL_LABEL in block.value)
        history = next(panel for panel in app.expander if panel.label == 'Version History')
        rows = [line.split('|') for line in history.markdown[0].value.splitlines()[2:]]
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
        self.assertAlmostEqual(reactor.exp.model.wall_area_m2, 2 * np.pi * 0.0125 * (0.0125 + 0.003))
        self.assertEqual(reactor.phase_bounds, [(0., 100.), (100., 150.)])
        self.assertEqual((reactor.pressure_bar, reactor.temp_C, reactor.mass_flow_g_h), (15., -29., 50.))
        self.assertFalse(np.any(reactor.ppm['H2SO4']))
