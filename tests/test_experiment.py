"""Experiment runner on a SYNTHETIC dataset (test-only: never used for reported results)."""
import random

import pytest

from src import config
from src.experiment import ExperimentSettings, experiments_table, list_experiments, run_experiment
from src.features import features_for_urls


def synthetic_frame(n_per_class: int, seed: int):
    rng = random.Random(seed)
    word = lambda: "".join(rng.choice("abcdefghijklmnop") for _ in range(rng.randint(4, 9)))
    gens = {
        "benign": lambda: f"https://{word()}.com/{word()}/{word()}",
        "phishing": lambda: f"http://{word()}-secure-login.{word()}.xyz/verify/account/signin.php?id={rng.randint(1, 999)}",
        "malware": lambda: f"http://198.51.100.{rng.randint(1, 254)}:8080/{word()}.exe",
        "defacement": lambda: f"http://{word()}.org/index.php?option=com_content&view=article&id={rng.randint(1, 99)}",
    }
    urls, labels = [], []
    for label, gen in gens.items():
        for _ in range(n_per_class):
            urls.append(gen())
            labels.append(label)
    df = features_for_urls(urls)
    df["label"] = labels
    df["label_id"] = [config.CLASS_TO_ID[l] for l in labels]
    df["registered_domain"] = [f"d{i}" for i in range(len(df))]
    return df


@pytest.fixture(scope="module")
def data():
    return synthetic_frame(60, 1), synthetic_frame(20, 2)


def test_experiment_trains_and_saves(tmp_path, data):
    train, val = data
    res = run_experiment(train, val, ExperimentSettings(max_rounds=30, num_leaves=7, min_child_samples=5),
                         out_dir=tmp_path)
    assert res.validation["macro_f1"] > 0.9          # synthetic classes are trivially separable
    assert (tmp_path / res.run_id / "model.txt").exists()
    runs = list_experiments(tmp_path)
    assert runs[0]["run_id"] == res.run_id
    assert len(experiments_table(runs)) == 1


def test_invalid_settings_rejected(data):
    train, val = data
    with pytest.raises(ValueError):
        run_experiment(train, val, ExperimentSettings(train_fraction=0), out_dir=None)
    with pytest.raises(ValueError):
        run_experiment(train, val, ExperimentSettings(feature_set="nope"), out_dir=None)
