import unittest
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from pages.neqsim_co2_kinetics import (
    CARBON_STEEL_WET_CO2_KINETICS, AutoclaveExperiment, CO2ImpurityKineticsModel,
    MODEL_VERSION, R_GAS, SPECIES_ATOM_COUNTS, _water_response,
)


class PlotVersionTests(unittest.TestCase):
    def setUp(self):
        model = CO2ImpurityKineticsModel
        flash = (20., 'liquid', dict.fromkeys(model.SPECIES, 1.))
        with patch.object(model, '_calculate_srk_fugacities', return_value=flash):
            self.run_case = AutoclaveExperiment(100., 50., 6.5, 5., 100.)
            self.run_case.set_phases([(0., {'O2': 2., 'NO': 1.}), (1., {})], termination_hour=2.).run()

    @patch.object(plt, 'show')
    def test_version_above_axes_on_every_static_figure(self, _show):
        for kind in ('reactants', 'products', 'surface_products', 'corrosion', 'ph', 'overview'):
            with self.subTest(kind=kind):
                fig, _ = (self.run_case.exp.plot_results() if kind == 'overview'
                          else self.run_case.build_plot(kind))
                self.addCleanup(plt.close, fig)
                fig.canvas.draw()
                label, = [t for t in fig.texts if t.get_text() == f'Model v{MODEL_VERSION}']
                box = label.get_window_extent()
                self.assertGreater(box.x0, 0.8 * fig.bbox.width)
                self.assertLessEqual(box.x1, fig.bbox.width)
                self.assertLessEqual(box.y1, fig.bbox.height)
                self.assertGreater(box.y0, max(ax.get_tightbbox().y1 for ax in fig.axes))

    def test_version_survives_reaction_step_selection_and_reset(self):
        fig = self.run_case.build_plot('interactive reactions', show=False)
        version = f'Model v{MODEL_VERSION}'
        self.assertEqual(fig.layout.annotations[0].text, version)
        for button in fig.layout.updatemenus[0].buttons:
            annotations = button.args[0]['annotations']
            self.assertEqual(sum(a['text'] == version for a in annotations), 1)
            if button.label != 'Full run':
                self.assertTrue(any(button.label in a['text'] for a in annotations))


class SteelSurfaceTests(unittest.TestCase):
    def calibrated_model(self):
        model = CO2ImpurityKineticsModel
        with patch.object(model, '_calculate_srk_fugacities', return_value=(20., 'liquid', {})):
            m = model(wall_area_m2=0.001)
            m.apply_calibrated_profile()
        return m

    def test_optional_wall_paths_use_their_reactants_and_track_acid(self):
        m = self.calibrated_model()
        m.phi_dict = dict.fromkeys(m.SPECIES, 1.)
        rates = m.get_reaction_rates(moisture_ppm=50.)
        state = np.zeros(len(m.SPECIES) + len(m.EXTRA_STATE_KEYS))
        so2, oxygen, water, acid, hydrogen = (m.SPECIES.index(s) for s in ('SO2', 'O2', 'H2O', 'H2SO4', 'H2'))
        cumulative = len(m.SPECIES) + m.EXTRA_STATE_KEYS.index('CumH2SO4')
        state[[so2, water]] = np.array([20., 50.]) * m.molar_density * 1e-6
        without_oxygen = m.rhs(0., state, rates)
        m.wall_so2_k_intrinsic = 1e-7
        np.testing.assert_array_equal(m.rhs(0., state, rates), without_oxygen)
        state[oxygen] = m.molar_density * 10e-6
        active = m.rhs(0., state, rates)
        m.wall_so2_k_intrinsic = 0.
        baseline = m.rhs(0., state, rates)
        delta = active - baseline
        self.assertGreater(delta[acid], 0.)
        np.testing.assert_allclose(delta[[so2, oxygen, water, cumulative]] / delta[acid], [-1., -.5, -1., 1.])
        m.wall_feco3_k_intrinsic = 1e-7
        delta = m.rhs(0., state, rates) - baseline
        self.assertGreater(delta[hydrogen], 0.)
        np.testing.assert_allclose(delta[water], -delta[hydrogen])

    def test_no_oxidation_honors_zero_and_negative_activation_energy(self):
        m = self.calibrated_model()
        m.set_dilute_redox(None)
        m.set_reaction_constants('R4', A_forward=1., Ea_forward_kJ_mol=0.)
        self.assertEqual(m.get_reaction_rates()['k4_f'], 1.)
        m.set_reaction_constants('R4', Ea_forward_kJ_mol=-10.)
        cold = m.get_reaction_rates()['k4_f']
        self.assertAlmostEqual(cold, np.exp(10000. / (R_GAS * m.T)))
        m.T += 30.
        self.assertGreater(cold, m.get_reaction_rates()['k4_f'])

    def test_wet_branches_conserve_atoms_and_record_gross_products(self):
        m = self.calibrated_model()
        m.phi_dict = dict.fromkeys(m.SPECIES, 1.)
        m.T = 248.15
        n = len(m.SPECIES)
        state = np.zeros(n + len(m.EXTRA_STATE_KEYS))
        for species, ppm in dict(H2S=1., NO2=3., SO2=20., H2O=50., O2=10., H2SO4=30.).items():
            state[m.SPECIES.index(species)] = ppm * m.molar_density * 1e-6
        state[n + m.EXTRA_STATE_KEYS.index('AcidSiteActivity')] = 0.8
        rates = m.get_reaction_rates(moisture_ppm=50.)
        enabled = m.rhs(0., state, rates)
        m.film_redox = None
        delta = enabled - m.rhs(0., state, rates)
        stored = delta[n + m.EXTRA_STATE_KEYS.index('FilmWater')]
        self.assertGreater(stored, 0.)
        for species in ('NH3', 'HNO3', 'H2SO4'):
            formed = delta[m.SPECIES.index(species)]
            self.assertGreater(formed, 0.)
            self.assertAlmostEqual(formed, delta[n + m.EXTRA_STATE_KEYS.index('Cum' + species)], delta=1e-15)
        for element in ('N', 'S', 'H', 'O'):
            net = sum(value * SPECIES_ATOM_COUNTS[s].get(element, 0)
                      for s, value in zip(m.SPECIES, delta[:n]))
            self.assertAlmostEqual(net + stored * SPECIES_ATOM_COUNTS['H2O'].get(element, 0),
                                   0., delta=1e-14)

    def test_film_releases_only_stored_water_after_feed_stops(self):
        m = self.calibrated_model()
        m.phi_dict = dict.fromkeys(m.SPECIES, 1.)
        result = m.simulate({}, duration_sec=3600., initial_wall_solid={'FilmWater': 1e-4})
        remaining = result['wall_solid']['FilmWater']
        self.assertTrue(0. < remaining[-1] < remaining[0])
        np.testing.assert_allclose(remaining + result['ppm']['H2O'] * m.molar_density * 1e-6, 1e-4)
        self.assertEqual(result['wall_solid']['CumH2SO4'][-1], 0.)

    def test_film_competition_requires_partial_wetting_and_steel(self):
        m = self.calibrated_model()
        m.T = 299.15
        dry = m._film_factors(20., 0., 1e-4, 0., 1.)
        partial = m._film_factors(20., 50., 1e-4, 0.5, 1.)
        self.assertGreater(partial[0], dry[0])
        self.assertLess(partial[1], dry[1])
        self.assertEqual(m._film_factors(20., 100., 1e-4, 1., 1.)[1], dry[1])
        self.assertEqual(m._film_reaction_rates(1.e-6, 0., 1.e-5, 10., dry[2], 2., 2.), (0., 0., 0.))
        m.wall_area_m2 = 0.
        self.assertEqual(m._film_factors(20., 50., 1e-4, 0.5, 1.), dry)
        self.assertEqual(m._film_reaction_rates(1.e-6, 50., 1.e-5, 10., 1., 2., 2.), (0., 0., 0.))

    def test_retained_water_promotes_transfer_and_slows_no_recycling(self):
        m = self.calibrated_model()
        m.T = 299.15
        args = (20., 50., 1.e-4, 0.5, 1.)
        fresh = m._film_factors(*args)
        loaded = m._film_factors(*args, stored_water=2.e-3)
        self.assertGreater(loaded[4], fresh[4])
        self.assertLess(loaded[1], fresh[1])
        self.assertEqual(m._film_factors(20., 50., 1.e-4, 1., 1., 2.e-3)[4], 0.)

    def test_fresh_acid_promotes_reversible_nox_exchange_until_diluted(self):
        m = self.calibrated_model()
        m.T = 299.15
        unit = m.molar_density * 1.e-6
        args = (20., 40., 15. * unit, 0.4)
        inactive = m._film_factors(*args, 0.)
        fresh = m._film_factors(*args, 1.)
        mature = m._film_factors(*args, 1., 300. * unit)
        self.assertEqual(inactive[5:], (1., 1.))
        self.assertTrue(fresh[5] > mature[5] > 1.)
        self.assertTrue(0. < fresh[6] < mature[6] < 1.)
        self.assertEqual(fresh[2], 0.)
        self.assertTrue(1. < m._so2_transfer(mature[4]) < 5.)
        args = (unit, 40., unit, 15. * unit, 0.)
        enhanced = m._wall_o2_rate(*args, transport=mature[4])
        self.assertGreater(enhanced, m._wall_o2_rate(*args))
        self.assertLessEqual(enhanced, m.wall_o2_max_flux * m.wall_area_m2 * 1.e3 / m.volume_ml)

    def test_wet_product_inhibition_requires_sulfide_and_active_sites(self):
        m = self.calibrated_model()
        self.assertEqual(m._wet_no_inhibition(4., 0., 50., 1., 0.), 1.)
        self.assertEqual(m._wet_no_inhibition(4., 2., 50., 0., 0.), 1.)
        active = m._wet_no_inhibition(4., 2., 50., 1., 0.)
        self.assertGreater(active, 0.)
        self.assertLess(active, m._wet_no_inhibition(4., 2., 50., 1., 70.e-6 * m.molar_density))

    def test_paired_sulfate_is_a_subset_of_reduced_nitrogen_branch(self):
        m = self.calibrated_model()
        def branch(water, no):
            return m._film_reaction_rates(1.e-6, water, 1.e-6, 1., 0., 2., no)

        extent, _, paired = branch(2., 2.)
        self.assertTrue(0. < paired < 7. * extent)
        self.assertEqual(branch(2., 0.)[2], 0.)
        self.assertLess(branch(50., 2.)[2], paired)

    def test_wet_sulfide_inhibition_is_relieved_by_oxygen(self):
        m = self.calibrated_model()

        def mobility(wet, oxygen):
            return m._r4_mobility(1e-5, 1e-5, 5e-5, oxygen, 0., wet)

        self.assertLess(mobility(1., 1e-6), mobility(1., 1e-3))
        self.assertLess(mobility(1., 1e-3), mobility(0., 1e-3))
        self.assertGreater(mobility(1., 0.), 0.)

    def test_dilute_oxidation_requires_activation_only_in_calibrated_profile(self):
        m = self.calibrated_model()
        m.molar_density = 1.
        unactivated = m._r4_mobility(1e-6, 0., 0., 1e-5, 0., 0.)
        self.assertLess(unactivated, m._r4_mobility(1e-6, 5e-5, 0., 1e-5, 0., 0.))
        self.assertLess(unactivated, m._r4_mobility(1e-6, 0., 1e-5, 1e-5, 0., 0.))
        m.set_dilute_redox(None)
        self.assertEqual(m._r4_mobility(1e-6, 0., 1e-5, 1e-5, 0., 1.), 1.)

    def test_phase_switch_does_not_smear_turnover_into_inactive_step(self):
        a = AutoclaveExperiment.__new__(AutoclaveExperiment)
        a.volume_ml = 100.
        a.phases = [('active', {}), ('inactive', {})]
        a.phase_bounds = [(0., 1.), (1., 2.)]
        a.exp = SimpleNamespace(_phase_models=[object(), object()])
        a.results = {'time_hours': np.arange(3.)}
        a._reaction_rate_series = None
        rates = [{'R4': np.full(2, 1e-6)}, {'R4': np.zeros(2)}]
        with patch.object(a, '_phase_reaction_rates', side_effect=rates):
            self.assertEqual(a.get_step_reaction_table()['Step'].tolist(), ['active'])
            self.assertAlmostEqual(a.get_reaction_table()['Integrated extent (mmol)'][0], 0.36)

    def test_phase_flash_and_repeat_run_do_not_use_last_temperature_for_startup(self):
        model = CO2ImpurityKineticsModel

        def flash(t, p):
            return (20. if t < 290. else 12., 'liquid', dict.fromkeys(model.SPECIES, 1.))

        with patch.object(model, '_calculate_srk_fugacities', side_effect=flash):
            a = AutoclaveExperiment(100., 50., 6.5, 5., 100.)
            feed = {'O2': 4., 'NO': 2., 'H2O': 10.}
            a.set_phases([(0., feed)], termination_hour=2.).run()
            first = a._compute_reaction_rate_series()['R4'].copy()
            first_balance = a.get_mass_balance_table()
            a.set_phases([(0., feed), (2., {'feed': feed, 'temp_C': 25.})], termination_hour=4.)
            for _ in range(2):
                a.run()
                np.testing.assert_allclose(a._compute_reaction_rate_series()['R4'][:len(first)], first, atol=0.)
                np.testing.assert_allclose(a.get_mass_balance_table()['Accumulation (mmol)'][:4],
                                           first_balance['Accumulation (mmol)'], atol=1e-12)
                self.assertAlmostEqual(a.exp.model.T, 298.15)

    def test_oxygen_limit_is_per_area_and_inert_wall_has_no_sink(self):
        m = self.calibrated_model()
        unit = m.molar_density * 1e-6
        args = (100 * unit, 500., 100 * unit, 0., 0.)
        rate = m._wall_o2_rate(*args)
        ceiling = m.wall_o2_max_flux * m.wall_area_m2 / (m.volume_ml * 1e-6) * 1e-3
        self.assertTrue(0.99 * ceiling < rate <= ceiling)
        m.wall_area_m2 *= 2
        self.assertAlmostEqual(m._wall_o2_rate(*args) / rate, 2.)
        m.wall_area_m2 = 0.
        self.assertEqual(m._wall_o2_rate(*args), 0.)

    def test_basal_reduction_on_fresh_steel_needs_water_and_is_inhibited_by_no(self):
        m = self.calibrated_model()
        unit = m.molar_density * 1e-6
        args = dict(C_NO2=10 * unit, C_O2_feed=0., C_O2=0.)
        rate = m._wall_no2_rate(**args, h2o_ppm=50.)
        self.assertGreater(rate, 0.)
        low = m._wall_no2_rate(C_NO2=unit, C_O2_feed=0., C_O2=0., h2o_ppm=50.)
        self.assertLess(low, rate / 10.)
        self.assertLess(m._wall_no2_rate(**args, h2o_ppm=50., C_NO=10 * unit), 0.01 * rate)
        self.assertEqual(m._wall_no2_rate(**args, h2o_ppm=0.), 0.)
        m.wall_area_m2 = 0.
        self.assertEqual(m._wall_no2_rate(**args, h2o_ppm=50.), 0.)

    def test_conditioned_dry_steel_reduces_only_available_no2(self):
        m = self.calibrated_model()
        unit = m.molar_density * 1.e-6
        args = dict(h2o_ppm=0., C_O2_feed=0., C_O2=0., cum_no2_exposure=600. * 3600. * unit)
        active = m._wall_no2_rate(50. * unit, **args)
        self.assertGreater(active, 0.)
        self.assertEqual(m._wall_no2_rate(0., **args), 0.)
        self.assertLess(m._wall_no2_rate(50. * unit, C_NO=10. * unit, **args), 0.01 * active)
        args['h2o_ppm'] = 30.
        conditioned = m._wall_no2_rate(50. * unit, **args)
        args['cum_no2_exposure'] = 0.
        self.assertLess(conditioned - m._wall_no2_rate(50. * unit, **args), active / 3.)
        m.wall_area_m2 = 0.
        self.assertEqual(m._wall_no2_rate(50. * unit, **args), 0.)

    def test_cold_so2_competes_for_no_recycling_but_not_at_room_temperature(self):
        m = self.calibrated_model()
        m.T = 298.15
        warm = m._r3a_base_so2_inhibition(20.)
        self.assertEqual(m._r4_acid_film_rate_constant(50., 20.), m._r4_acid_film_rate_constant(50., 0.))
        m.T = 248.15
        self.assertTrue(warm < m._r3a_base_so2_inhibition(20.) < 1.)
        self.assertLess(m._r4_acid_film_rate_constant(50., 20.), m._r4_acid_film_rate_constant(50., 0.))

    def test_shortening_same_bore_does_not_amplify_no_activity(self):
        m = self.calibrated_model()
        m.set_reactor_geometry(diameter_cm=6.5, volume_ml=330.)
        initial = m._r4_surface_factor()
        m.set_reactor_geometry(volume_ml=60.)
        self.assertEqual(m._r4_surface_factor(), initial)
        m.set_reactor_geometry(diameter_cm=2.3)
        self.assertGreater(m._r4_surface_factor(), initial)

    def test_no_inhibits_acid_activated_steel_unless_reduced_sulfur_competes(self):
        model = CO2ImpurityKineticsModel
        with patch.object(model, '_calculate_srk_fugacities', return_value=(20., 'liquid', {})):
            m = model(wall_area_m2=0.001, wall_no2_k_intrinsic=1e-5, wall_no2_h2o_ppm_ref=1.)
        m.set_dilute_redox(CARBON_STEEL_WET_CO2_KINETICS['dilute_redox'])
        m.set_r15_sulfur_gate(ref_ppm=0.1, hill_n=4.)
        m.set_wall_no2_no_cap(ppm=1., hill_n=4., gas_weighted=True)

        def inhibition_ratio(h2s):
            unit = m.molar_density * 1e-6
            args = dict(C_NO2=unit, h2o_ppm=10., C_H2S_raw=h2s * unit, C_H2SO4_raw=unit)
            return m._wall_no2_rate(**args, C_NO=2 * unit) / m._wall_no2_rate(**args, C_NO=0.)

        self.assertLess(inhibition_ratio(0.), 0.1)
        self.assertGreater(inhibition_ratio(1.), 0.9)
        m.molar_density = 1.
        self.assertLess(inhibition_ratio(1.), 0.1)


class AutoclaveObservationTests(unittest.TestCase):
    def setUp(self):
        # Isolate the observation model from the thermodynamics backend.
        a = self.run_data = AutoclaveExperiment.__new__(AutoclaveExperiment)
        a.volume_ml = 100
        a.material = 'carbon_steel'
        a.phase_bounds = [(0, 1), (1, 3), (3, 4)]
        a.exp = SimpleNamespace(model=SimpleNamespace(wall_area_m2=0.001), phases=[
            dict(mass_flow_g_h=flow, feed_ppm={'NO2': 1., 'H2S': 2.})
            for flow in [44.0095, 0., 44.0095]])
        a.exp._phase_models = [SimpleNamespace(T=298.15) for _ in a.phase_bounds]
        a.results = dict(time_hours=np.arange(5.),
                         ppm={'H2O': np.array([0., 10., 0., 0., 0.])},
                         wall_solid={s: np.array([0., 1., 1., 1., 1.])
                                     for s in ['CumH2SO4', 'CumHNO3', 'CumNH3']})

    def test_dry_storage_lags_ramp_holds_without_flow_and_releases(self):
        a = self.run_data
        observed = a.get_outlet_ppm(100)['H2O']
        self.assertTrue(0 < observed[1] < 10)
        np.testing.assert_array_equal(observed[1:4], np.full(3,observed[1]))
        self.assertTrue(0 < observed[4] < observed[3])
        np.testing.assert_array_equal(a.get_outlet_ppm()['H2O'], [0.,10.,0.,0.,0.])
        with self.assertRaises(ValueError):
            a.get_outlet_ppm(-1)

    def test_offgas_wash_collects_nothing_during_a_closed_hold(self):
        a = self.run_data
        for species in ('NH3', 'HNO3', 'H2SO4'):
            a.ppm[species] = np.full_like(a.t_h, 10.)
        wash = a.get_wash_water_pH_table(1000.)
        for species in ('NH3', 'HNO3', 'H2SO4'):
            np.testing.assert_allclose(wash[species + '_total_mol_L'] * 1e6, [0., 10., 10., 10., 20.])

    def test_cold_bypass_conserves_water_and_cooling_does_not_purge_loaded_sites(self):
        t = np.arange(0., 4000., 0.5)
        flow = np.full(len(t)-1, 50.)
        water = np.where(t < 300., 55., 0.)
        # Finish with a warm flush to empty the slowly exchanging cold sites.
        temperatures = np.where((t[:-1] >= 150.) & (t[:-1] < 600.), -25., 20.)
        signal = _water_response(t, water, np.zeros_like(t), flow, 896., temperatures)
        self.assertLessEqual(signal.max(), 55. + 1e-9)
        self.assertLess(signal[-1], 1.e-12)
        self.assertAlmostEqual(signal.sum(), np.sum((water[1:] + water[:-1]) / 2), places=6)
        cold = _water_response(t, water, np.zeros_like(t), flow, 896., np.full_like(flow, -25.))
        self.assertGreater(cold[1], signal[1])

    def test_cold_start_water_is_finite_external_and_can_be_disabled(self):
        a = self.run_data
        a.exp._phase_models[0].T = 248.15
        a.ppm['H2O'][:] = 0.
        signal = a.get_outlet_ppm(100.)['H2O']
        self.assertGreater(signal[1], 0.)
        np.testing.assert_array_equal(signal[1:4], np.full(3, signal[1]))
        np.testing.assert_array_equal(a.get_outlet_ppm(100., dry_circuit=True)['H2O'], np.zeros(5))
        np.testing.assert_array_equal(a.ppm['H2O'], np.zeros(5))

        t = np.arange(0., 1000., 0.25)
        flow = np.full(len(t)-1, 50.)
        temperatures = np.where(t[:-1] < 50., -25., 20.)
        signal = _water_response(t, t*0., t*0., flow, 100., temperatures, initial_storage=15.)
        self.assertLess(signal[-1], 1.e-12)
        self.assertAlmostEqual(np.sum(signal[1:] * flow * np.diff(t)) / 100., 15.)

    def test_dry_h2s_preconditioning_delays_water_but_does_not_destroy_it(self):
        t = np.arange(0., 2000., 0.25)
        water = np.where((t >= 10) & (t < 20), 100., 0.)
        flow = np.full(len(t)-1, 50.)
        clean = _water_response(t, water, np.zeros_like(t), flow, 100.)
        conditioned = _water_response(t, water, np.where(t < 10, 20., 0.), flow, 100.)
        self.assertLess(conditioned[45], clean[45])
        self.assertTrue((conditioned >= 0.).all())
        self.assertAlmostEqual(conditioned.sum(), water.sum(), places=7)

    def test_recovery_is_feed_bounded_not_a_second_formation_inventory(self):
        a = self.run_data
        raw = a.get_autoclave_wash_table(30)
        estimate = a.get_autoclave_wash_table(30,recovery=True)
        np.testing.assert_allclose(estimate.SO4_umol,[0,2,2,2,4])
        np.testing.assert_allclose(estimate.NO3_umol+estimate.NH4_umol,[0,1,1,1,2])
        self.assertGreater(raw.NO3_umol.iloc[-1],estimate.NO3_umol.iloc[-1])
        dilute = a.get_autoclave_wash_table(60,recovery=True)
        np.testing.assert_allclose(estimate.SO4_mg_L,2*dilute.SO4_mg_L)
        np.testing.assert_allclose(estimate.SO4_umol,dilute.SO4_umol)

    def test_no_acid_no_ammonium_trapping(self):
        a = self.run_data
        for key in ['CumH2SO4', 'CumHNO3']:
            a.wall_solid[key][:] = 0
        self.assertTrue((a.get_autoclave_wash_table(30,recovery=True).NH4_umol==0).all())
        a.material = 'inert'
        with self.assertRaises(ValueError):
            a.get_autoclave_wash_table(30,recovery=True)

    def test_co_recovery_counts_paired_products_once_and_respects_feed(self):
        a = self.run_data
        a.wall_solid['CumPairedSO4'] = np.array([0., 3.5e-6, 3.5e-6, 3.5e-6, 7.e-6])
        a.wall_solid['CumH2SO4'] = a.wall_solid['CumPairedSO4'].copy()
        a.wall_solid['CumHNO3'][:] = 0.
        recovered = a.get_autoclave_wash_table(30, recovery=True)
        np.testing.assert_allclose(recovered.SO4_umol, [0., .35, .35, .35, .7])
        np.testing.assert_allclose(recovered.NH4_umol, [0., .4, .4, .4, .8])
        a.wall_solid['CumPairedSO4'] *= 100.
        a.wall_solid['CumH2SO4'] *= 100.
        recovered = a.get_autoclave_wash_table(30, recovery=True)
        self.assertTrue((recovered.NH4_umol <= a._fed_element_umol('N')).all())
        self.assertTrue((recovered.SO4_umol <= a._fed_element_umol('S')).all())
