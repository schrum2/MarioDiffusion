import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class BatchPostprocessingTests(unittest.TestCase):
    def test_unconditional_samples_are_skipped_for_mm2_and_mmlv(self):
        train = (ROOT / "batch" / "train-diffusion.bat").read_text()
        post = train.split('if /I "%POST_EVALUATION%"=="yes" (', 1)[1]
        sampling, evaluation = post.split("REM Step 4:", 1)

        self.assertRegex(
            sampling,
            r'if /I not "%GAME%"=="MM2" if /I not "%GAME%"=="MMLV" \('
            r'[\s\S]*?call batch\\run_diffusion_multi\.bat %MODEL_DIR% regular %GAME%'
            r'[\s\S]*?call batch\\run_diffusion_multi\.bat %MODEL_DIR% %TYPE% %GAME%'
            r'[\s\S]*?--event "diffusion samples"\s*\)',
        )
        self.assertIn('if /I "%UNCONDITIONAL%"=="false" (', evaluation)
        self.assertIn("call batch\\evaluate_caption_adherence_multi.bat", evaluation)

    def test_random_captions_are_skipped_but_real_captions_are_evaluated(self):
        evaluate = (ROOT / "batch" / "evaluate_caption_adherence_multi.bat").read_text()
        random_section, real_section = evaluate.split(
            "REM LevelsAndCaptions captions come from real scenes.", 1
        )
        self.assertRegex(
            random_section,
            r'if /I not "%DATA_TYPE%"=="llm" if /I not "%GAME%"=="MM2" '
            r'if /I not "%GAME%"=="MMLV" \([\s\S]*'
            r'_RandomTest-%DATA_TYPE%\.json[\s\S]*'
            r'if /I "%COMPARE_CHECKPOINTS%"=="yes" \([\s\S]*'
            r'_RandomTest-%DATA_TYPE%\.json',
        )
        self.assertEqual(len(re.findall(r"python evaluate_caption_adherence\.py", random_section)), 2)
        self.assertIn("--json %REAL_CAPTIONS_JSON%", real_section)
        self.assertIn("--json %TEST_DATA% --compare_checkpoints", real_section)


if __name__ == "__main__":
    unittest.main()
