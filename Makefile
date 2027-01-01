define READMES_SCRIPT
import sys
from pathlib import Path

from inspect_evals_utils.readmes.generate import (
    CONTRIBUTORS_KEY,
    OPTIONS_KEY,
    PARAMETERS_KEY,
    USAGE_KEY,
    build_contributors_section,
    build_options_section,
    build_parameters_section,
    build_usage_section,
    discover_evals,
    missing_tasks,
    readme_contents,
    rewrite_readme,
)

check = "--check" in sys.argv[1:]
readme = Path("README.md")
if not readme.is_file():
    sys.exit("error: root README.md not found")
evals = discover_evals(Path("src"))
if len(evals) != 1:
    sys.exit(f"error: expected 1 eval under src/, found {len(evals)}")
eval_info = evals[0]
missing = missing_tasks(eval_info)
if missing:
    sys.exit(f"error: cannot import tasks: {', '.join(missing)}")
sections = [
    (CONTRIBUTORS_KEY, build_contributors_section(eval_info)),
    (USAGE_KEY, build_usage_section(eval_info)),
    (OPTIONS_KEY, build_options_section(eval_info)),
    (PARAMETERS_KEY, build_parameters_section(eval_info)),
]
matched = 0
changed = []
for key, contents in sections:
    if readme_contents(readme, key).contains_key:
        matched += 1
        if rewrite_readme(readme, key, contents, check=check):
            changed.append(key)
if matched == 0:
    sys.exit("error: no auto-generated section markers found in README.md")
if check and changed:
    print("README.md out of date:", ", ".join(changed), file=sys.stderr)
    sys.exit(1)
action = "up to date" if check else ("updated" if changed else "already up to date")
print(f"README.md ({matched} generated sections): {action}")
endef
export READMES_SCRIPT

check:
	uv run ruff check
	uv run ruff format --check
	uv run basedpyright src tests
	uv run inspect-evals-lint --all
	$(MAKE) check-readmes
	uv run pre-commit run --all-files

test:
	uv run pytest

readmes:
	uv run python -c "$$READMES_SCRIPT"

check-readmes:
	uv run python -c "$$READMES_SCRIPT" --check

hooks:
	uv run pre-commit install

.PHONY: check test readmes check-readmes hooks
