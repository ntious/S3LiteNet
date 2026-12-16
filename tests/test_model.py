"""Architecture facts stated in the paper (Section 3)."""
import torch

from s3litenet.efficiency import dense_linear_macs
from s3litenet.models import S3LiteNet, build_torch_model, count_trainable_parameters


def test_canonical_parameter_count_and_macs():
    net = S3LiteNet(12, (12, 6))
    assert count_trainable_parameters(net) == 313
    assert dense_linear_macs(net, 12) == 12 * 12 + 12 * 6 + 6 * 1 == 222


def test_soft_path_is_default_and_dropout_off_in_eval():
    torch.manual_seed(0)
    net = S3LiteNet(12, (12, 6), dropout=0.3).eval()
    x = torch.rand(8, 12)
    assert torch.equal(net(x), net(x))
    assert torch.equal(net(x), net(x, hard_masks=False))


def test_thresholded_path_equals_soft_path_with_binary_masks():
    torch.manual_seed(0)
    net = S3LiteNet(12, (12, 6), tau=0.5).eval()
    with torch.no_grad():
        for b in net.blocks:
            b.alpha.copy_(torch.linspace(-3, 3, b.alpha.numel()))
    x = torch.rand(4, 12)
    hard = net(x, hard_masks=True)
    with torch.no_grad():
        for b in net.blocks:
            b.alpha.copy_(torch.where(torch.sigmoid(b.alpha) >= 0.5, torch.tensor(50.0), torch.tensor(-50.0)))
    assert torch.allclose(hard, net(x), atol=1e-6)


def test_ablations_and_param_matched_budget():
    assert count_trainable_parameters(build_torch_model("s3litenet_no_asb", 12, {"h1": 12, "h2": 6})) == 156 + 78 + 7
    no_ssa = build_torch_model("s3litenet_no_ssa", 12, {"h1": 12, "h2": 6})
    assert count_trainable_parameters(no_ssa) == 313 - 3 * (12 + 6)
    pm = build_torch_model("param_matched_mlp", 12, {"h1": 16, "h2": 8})
    assert count_trainable_parameters(pm) == 12 * 16 + 16 + 16 * 8 + 8 + 9 <= 400


def test_variant_parameter_count_and_companding_fixed_points():
    net = build_torch_model("s3litenet_plus", 12, {"h1": 12, "h2": 6, "companding_init_log_k": 3.0})
    assert count_trainable_parameters(net) == 313 + 12
    x = torch.tensor([[0.0] * 6 + [1.0] * 6])
    assert torch.allclose(net.companding(x), x)
    assert torch.allclose(net.companding(-x), -x)
