from pathlib import Path
import math
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from qrpie.backtester import EventDrivenBacktester, TargetWeightStrategy
from qrpie.data_simulation import default_asset_universe, generate_synthetic_market_data
from qrpie.engine import run_engine
from qrpie.optimization import MeanVarianceOptimizer, optimization_inputs_from_market_data
from qrpie.risk import calculate_risk_report


class EngineTests(unittest.TestCase):
    def test_simulation_generates_expected_shape(self) -> None:
        config = default_asset_universe()
        data = generate_synthetic_market_data(config)
        self.assertEqual(len(data.assets), 5)
        self.assertEqual(len(data.prices), config.trading_days)
        self.assertEqual(len(data.log_return_matrix()), config.trading_days - 1)

    def test_optimizer_returns_bounded_normalized_weights(self) -> None:
        config = default_asset_universe()
        data = generate_synthetic_market_data(config).slice(0, 252)
        inputs = optimization_inputs_from_market_data(data, upper_bound=0.55)
        result = MeanVarianceOptimizer().optimize(inputs)
        self.assertAlmostEqual(sum(result.weights.values()), 1.0, places=8)
        for weight in result.weights.values():
            self.assertGreaterEqual(weight, 0.0)
            self.assertLessEqual(weight, 0.55)
        self.assertTrue(math.isfinite(result.sharpe))

    def test_backtester_produces_snapshots_and_trades(self) -> None:
        config = default_asset_universe()
        data = generate_synthetic_market_data(config).slice(252, 360)
        strategy = TargetWeightStrategy(
            {"US_EQ": 0.35, "INTL_EQ": 0.20, "GOVT_BD": 0.25, "CREDIT": 0.15, "COMDTY": 0.05},
            rebalance_days=21,
        )
        result = EventDrivenBacktester(starting_capital=1_000_000).run(data, strategy)
        self.assertEqual(len(result.snapshots), len(data.prices))
        self.assertGreater(len(result.trades), 0)
        self.assertGreater(result.final_equity, 0.0)

    def test_risk_report_is_finite(self) -> None:
        config = default_asset_universe()
        data = generate_synthetic_market_data(config).slice(252, 500)
        strategy = TargetWeightStrategy(
            {"US_EQ": 0.30, "INTL_EQ": 0.20, "GOVT_BD": 0.30, "CREDIT": 0.15, "COMDTY": 0.05}
        )
        result = EventDrivenBacktester(starting_capital=1_000_000).run(data, strategy)
        report = calculate_risk_report(result)
        self.assertTrue(math.isfinite(report.sharpe))
        self.assertGreaterEqual(report.historical_var_95, 0.0)
        self.assertGreaterEqual(report.historical_cvar_95, report.historical_var_95)

    def test_end_to_end_engine_writes_dashboard(self) -> None:
        with tempfile.TemporaryDirectory() as tempdir:
            output = Path(tempdir) / "dashboard.html"
            run = run_engine(output_path=output, trading_days=420, training_days=126)
            self.assertTrue(output.exists())
            self.assertIn("Quantitative Risk", output.read_text(encoding="utf-8"))
            self.assertEqual(run.dashboard_path, output)


if __name__ == "__main__":
    unittest.main()
