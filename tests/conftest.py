import glob
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pytest_addoption(parser):
    parser.addoption(
        "--models",
        default=os.path.join(ROOT, "models"),
        help="directory with the model_zoo QONNX models (default: models/)",
    )
    parser.addoption(
        "--board",
        action="store_true",
        help="also run the tests marked board, on PULP on the ZCU102 (FPGA programmed, PULP in its boot ROM)",
    )


def pytest_collection_modifyitems(config, items):
    # board tests need the ZCU102 attached and ready: only with --board
    if not config.getoption("--board"):
        skip = pytest.mark.skip(reason="needs the ZCU102: pytest tests --board")
        for item in items:
            if "board" in item.keywords:
                item.add_marker(skip)


def pytest_generate_tests(metafunc):
    # one test per .onnx in --models
    if "model" in metafunc.fixturenames:
        # absolute: every test then runs in its own directory (_cwd), where a relative --models is meaningless
        files = sorted(glob.glob(os.path.join(os.path.abspath(metafunc.config.getoption("--models")), "*.onnx")))
        ids = [os.path.basename(f)[: -len(".onnx")].replace(" ", "_") for f in files]
        metafunc.parametrize("model", files, ids=ids)


@pytest.fixture
def smallest_model(request):
    # tests that need one model, not every model: the smallest file in --models
    files = glob.glob(os.path.join(os.path.abspath(request.config.getoption("--models")), "*.onnx"))
    if not files:
        pytest.skip("no models in --models")
    return min(files, key=os.path.getsize)


@pytest.fixture(autouse=True)
def _cwd(tmp_path, monkeypatch):
    # DORY writes its logs to ./logs: keep them in the test's directory, not over the notebook's
    monkeypatch.chdir(tmp_path)
