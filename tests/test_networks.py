"""History encoder contracts, including portable stateless ONNX inference."""

from dataclasses import replace

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from common.networks import ENCODER_KINDS, make_encoder
from common.task_spec import TaskSpec


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("kind", ENCODER_KINDS)
@pytest.mark.parametrize("batch", [1, 7])
def test_output_and_gradients(kind, batch):
    spec = TaskSpec()
    torch.manual_seed(8)
    encoder = make_encoder(kind, spec)
    history = torch.randn(batch, spec.control.history_len, spec.control.obs_dim)
    output = encoder(history)
    assert output.shape == (batch, spec.encoder.feature_dim)
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()
    output.sum().backward()
    for parameter in encoder.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("kind", ENCODER_KINDS)
def test_parameter_budget(kind):
    spec = TaskSpec()
    count = sum(parameter.numel() for parameter in make_encoder(kind, spec).parameters())
    assert 0.8 * spec.encoder.param_budget <= count <= 1.2 * spec.encoder.param_budget


@pytest.mark.parametrize("kind", ENCODER_KINDS)
def test_seed_and_stateless_history(kind):
    spec = TaskSpec()
    torch.manual_seed(12)
    first = make_encoder(kind, spec)
    torch.manual_seed(12)
    second = make_encoder(kind, spec)
    for left, right in zip(first.parameters(), second.parameters(), strict=True):
        assert torch.equal(left, right)
    history = torch.randn(2, spec.control.history_len, spec.control.obs_dim)
    original = first(history)
    assert torch.equal(original, second(history))
    changed = history.clone()
    changed[:, 0] += 10
    assert not torch.equal(original, first(changed))
    assert torch.equal(original, first(history))


@pytest.mark.parametrize("kind", ENCODER_KINDS)
def test_onnx_dynamic_batch(kind, tmp_path):
    spec = TaskSpec()
    torch.manual_seed(23)
    encoder = make_encoder(kind, spec).eval()
    path = tmp_path / f"{kind}.onnx"
    example = torch.randn(1, spec.control.history_len, spec.control.obs_dim)
    torch.onnx.export(
        encoder,
        (example,),
        str(path),
        opset_version=17,
        input_names=["history"],
        output_names=["features"],
        dynamic_axes={"history": {0: "batch"}, "features": {0: "batch"}},
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    for batch in (1, 5):
        history = torch.randn(batch, spec.control.history_len, spec.control.obs_dim)
        with torch.no_grad():
            expected = encoder(history).numpy()
        actual = session.run(["features"], {"history": history.numpy()})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("kind", ENCODER_KINDS)
def test_custom_spec(kind):
    default = TaskSpec()
    spec = replace(
        default,
        control=replace(default.control, history_len=9, obs_dim=6),
        encoder=replace(
            default.encoder,
            feature_dim=17,
            mlp_hidden_sizes=(24,),
            lstm_hidden_size=16,
            gru_hidden_size=20,
            recurrent_layers=2,
            transformer_dim=12,
            transformer_heads=3,
            transformer_feedforward_dim=28,
            transformer_layers=1,
        ),
    )
    assert make_encoder(kind, spec)(torch.randn(2, 9, 6)).shape == (2, 17)


def test_unknown_kind():
    with pytest.raises(ValueError, match="Unknown encoder kind"):
        make_encoder("unknown", TaskSpec())


def test_tcn_causality():
    spec = TaskSpec()
    torch.manual_seed(4)
    encoder = make_encoder("tcn", spec)
    history = torch.randn(2, spec.control.history_len, spec.control.obs_dim)
    cut = spec.control.history_len // 2
    changed = history.clone()
    changed[:, cut:] += 10
    expected = encoder.sequence_features(history)[:, :cut]
    torch.testing.assert_close(encoder.sequence_features(changed)[:, :cut], expected)
    torch.testing.assert_close(encoder.sequence_features(history[:, :cut]), expected)


def test_tcn_oldest_step_reaches_newest_feature():
    spec = TaskSpec()
    encoder = make_encoder("tcn", spec)
    with torch.no_grad():
        for parameter in encoder.parameters():
            parameter.fill_(0.01)
        history = torch.zeros(1, spec.control.history_len, spec.control.obs_dim)
        original = encoder(history)
        history[:, 0] = 1
        assert (encoder(history) > original).all()


def test_cfc_elapsed_time_and_long_sequence():
    spec = TaskSpec()
    torch.manual_seed(5)
    encoder = make_encoder("cfc", spec)
    slower = make_encoder("cfc", replace(spec, control=replace(spec.control, dt=0.4)))
    slower.load_state_dict(encoder.state_dict())
    history = torch.randn(2, 1024, spec.control.obs_dim)
    with torch.no_grad():
        output = encoder(history)
        changed = slower(history)
    assert torch.isfinite(output).all() and torch.isfinite(changed).all()
    assert not torch.allclose(output, changed)
