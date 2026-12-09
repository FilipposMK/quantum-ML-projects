"""Regression checks for repeated Markdown escaping and damaged image links."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from check_documentation import text_issues, check_repository


class DocumentationTests(unittest.TestCase):
    def test_detects_single_and_repeated_path_escapes(self):
        for count in [1, 3, 7, 31]:
            with self.subTest(count=count):
                self.assertTrue(text_issues('python scripts/run' + '\\' * count + '_experiment.py'))
        self.assertTrue(text_issues(r'python -m pip install -e ".\[notebook]"'))
        self.assertFalse(text_issues('python scripts/run_experiment.py --config configs/pca_pqc_cv.json'))

    def test_preserves_math_and_windows_paths(self):
        for text in [r'$\frac{1}{N}\sum_i z_\theta(x_i)$', r'$\mathrm{file\_name.py}$',
                     r'C:\_cache\model.py', r'\\server\_share\model.py']:
            self.assertFalse(text_issues(text), text)

    def test_images_and_local_links(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'plot.png').write_bytes(b'placeholder')
            readme = root / 'README.md'
            readme.write_text(r'!\[Plot](plot.png)')
            self.assertEqual(len(check_repository(root)[1]), 1)
            readme.write_text('![Plot](plot.png)')
            self.assertEqual(check_repository(root), (1, []))
            readme.write_text('![Plot](missing.png)')
            self.assertEqual(len(check_repository(root)[1]), 1)


if __name__ == '__main__':
    unittest.main()
