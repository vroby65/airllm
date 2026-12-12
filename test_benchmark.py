import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import benchmark
from benchmark_cases import CASES


class BenchmarkTest(unittest.TestCase):
    def test_scores_facts_independently_of_length_and_references(self):
        case = CASES[2]
        result = benchmark.assess_reply(case, '''La proposta A è la mia scelta [D1].

**VERIFICA:**
```json
{"proposta": "a", "costo_euro": 10900, "residuo_euro": 1300}
```''')
        self.assertEqual(result.fields, {"proposta": "a", "costo_euro": 10900, "residuo_euro": 1300})
        self.assertEqual(result.correct, {"proposta", "costo_euro"})
        self.assertEqual(result.words, 7)
        self.assertEqual(result.references, ("D1",))

    def test_boolean_fields_do_not_match_numbers_and_invalid_json_is_reported(self):
        case = CASES[3]
        result = benchmark.assess_reply(case, 'VERIFICA: {"attribuzione_causale": 0}')
        self.assertEqual(result.correct, set())
        self.assertIsNone(benchmark.assess_reply(case, "VERIFICA: {incompleta").fields)

    def test_report_covers_both_modes_and_preserves_responses(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rapporto.md"
            model = Mock()
            output = 'Scelgo il percorso che riduce l’attesa.\nVERIFICA: {"arrivo_e": 13}'
            with (
                patch.object(benchmark, "load_model", return_value=model) as loader,
                patch.object(benchmark, "generate_reply", return_value=benchmark.Run(output, 63, 1.5)) as generate,
                redirect_stdout(io.StringIO()),
            ):
                status = benchmark.run_benchmark((CASES[0],), "cpu", path)

            self.assertEqual(status, 0)
            self.assertEqual([call.args for call in loader.call_args_list], [(False, "cpu"), (True, "cpu")])
            self.assertEqual([call.args[1] for call in generate.call_args_list], [CASES[0], CASES[0]])
            report = path.read_text(encoding="utf-8")
            self.assertIn("### Standard", report)
            self.assertIn("### Loop", report)
            self.assertIn("Completato", report)
            self.assertEqual(report.count(output), 2)

    def test_report_retains_results_on_failure_and_interrupt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rapporto.md"
            with (
                patch.object(benchmark, "load_model", return_value=Mock()),
                patch.object(benchmark, "generate_reply", side_effect=[
                    benchmark.Run("Risposta conservata", 7, 1), RuntimeError("errore di prova"), KeyboardInterrupt,
                ]),
                redirect_stdout(io.StringIO()),
            ):
                status = benchmark.run_benchmark(CASES[:2], "cpu", path)

            self.assertEqual(status, 130)
            report = path.read_text(encoding="utf-8")
            self.assertIn("Interrotto", report)
            self.assertIn("Risposta conservata", report)
            self.assertIn("errore di prova", report)
            self.assertIn("Da eseguire", report)


if __name__ == "__main__":
    unittest.main()
