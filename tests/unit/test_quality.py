from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from schedocr.bench.quality import ground_truth, read_scores, score_run, scorer_config
from schedocr.bench.reference import reference_options
from schedocr.config.loader import load_catalog
from schedocr.core.kinds import TaskKind

RECORDS = [{"page_info": {"image_path": f"{name}.jpg"}} for name in ("a", "b", "c")]
METRICS = {
    "text_block": {"all": {"Edit_dist": {"ALL_page_avg": 0.1}}},
    "display_formula": {"all": {"Edit_dist": {"ALL_page_avg": 0.2}, "CDM": {"all": 0.9}}},
    "table": {"all": {"TEDS": {"all": 0.75}}},
    "reading_order": {"all": {"Edit_dist": {"ALL_page_avg": 0.05}}},
}


def test_only_the_predicted_pages_are_scored() -> None:
    assert ground_truth(RECORDS, ["a.md", "c.md"]) == [RECORDS[0], RECORDS[2]]
    with pytest.raises(ValueError, match="no annotation"):
        ground_truth(RECORDS, ["a.md", "z.md"])


def test_headline_scores_and_overall() -> None:
    s = read_scores(METRICS, pages=3)
    assert (s.text_edit, s.table_teds, s.formula_cdm) == (0.1, 75.0, 90.0)
    assert s.overall == pytest.approx((90 + 75 + 90) / 3)
    no_cdm = {**METRICS, "display_formula": {"all": {"Edit_dist": {"ALL_page_avg": 0.2}}}}
    assert read_scores(no_cdm, pages=3).overall is None


def test_cdm_is_asked_for_only_when_wanted() -> None:
    metrics = scorer_config("gt", "pred", cdm=False, workers=2)["end2end_eval"]["metrics"]
    assert metrics["display_formula"]["metric"] == ["Edit_dist"]


def test_a_run_is_scored_by_an_external_scorer(tmp_path: Path) -> None:
    # a stand-in scorer: a package ``src.cli`` whose main writes a metric file
    scorer = tmp_path / "scorer"
    (scorer / "src").mkdir(parents=True)
    (scorer / "src" / "__init__.py").write_text("")
    (scorer / "src" / "cli.py").write_text(
        "import json, pathlib\n"
        "def main(argv):\n"
        "    pathlib.Path('result').mkdir()\n"
        f"    pathlib.Path('result/x_metric_result.json').write_text({json.dumps(METRICS)!r})\n"
    )
    run = tmp_path / "run"
    (run / "pages").mkdir(parents=True)
    (run / "pages" / "b.md").write_text("text")
    annotations = tmp_path / "gt.json"
    annotations.write_text(json.dumps(RECORDS))
    s = score_run(run, annotations, scorer_dir=scorer, python=Path(sys.executable))
    assert s.pages == 1 and s.text_edit == 0.1
    assert json.loads((run / "score" / "ground_truth.json").read_text()) == [RECORDS[1]]
    assert json.loads((run / "score" / "scores.json").read_text())["overall"] is not None


def test_the_reference_runs_the_catalog_models() -> None:
    catalog = load_catalog(Path("configs/models.yaml"))
    init = reference_options(catalog).init
    det = catalog.models[catalog.use[TaskKind.TEXT_DET]].options
    assert init["text_detection_model_name"] == det["model_name"]
    assert init["text_det_limit_side_len"] == det["predictor"]["limit_side_len"]
    assert init["use_region_detection"] is False
