"""Build the public Skill ZIP from an explicit list. Run from the source checkout."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
FILES = """
SKILL.md LICENSE README.md ATTRIBUTION.md requirements.txt requirements-dev.txt
alpha_workflow/__init__.py alpha_workflow/data.py alpha_workflow/expression.py
alpha_workflow/portfolio.py alpha_workflow/reference.py alpha_workflow/run.py
alpha_workflow/statistics.py configs/registry.json configs/reuse.json
docs/INPUT_CONTRACT.md docs/workswarm-af36-execution.json examples/GENERATOR.json
examples/reuse_sessions.csv examples/reuse_synthetic.csv scripts/check_known_answers.py
scripts/sample.py tests/test_engine.py tests/test_evaluation_window.py tests/test_skill.py
""".split()


def build():
    dest = ROOT / "dist/workswarm-alpha-research.zip"
    dest.parent.mkdir(exist_ok=True)
    with ZipFile(dest, "w") as archive:
        for name in sorted(FILES):
            info = ZipInfo("workswarm-alpha-research/" + name)
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (ROOT / name).read_bytes(), compress_type=ZIP_DEFLATED)
    print(dest)


if __name__ == "__main__":
    build()
