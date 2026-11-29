"""第一课：先预测输出，再运行；只依赖 PyTorch，默认使用 CPU。"""

import torch


def main():
    torch.manual_seed(42)
    features = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    weights = torch.tensor([[2.0], [-1.0]])
    predictions = features @ weights + 0.5
    print(
        "1. 输入 shape/dtype/device:", features.shape, features.dtype, features.device
    )
    print("2. 矩阵乘法 + 广播:", predictions.tolist())
    assert predictions.shape == (4, 1)
    assert torch.allclose(predictions, torch.tensor([[0.5], [2.5], [4.5], [6.5]]))

    x = torch.tensor(2.0, requires_grad=True)
    loss = (3 * x - 1) ** 2
    loss.backward()
    print("3. loss:", loss.item(), "梯度:", x.grad.item())
    # 链式法则：2*(3x-1)*3，x=2 时为 30。
    assert torch.isclose(x.grad, torch.tensor(30.0)).item()

    # 重建计算图，再 backward：梯度默认累加。
    ((3 * x - 1) ** 2).backward()
    print("4. 未清空的累计梯度:", x.grad.item())
    assert torch.isclose(x.grad, torch.tensor(60.0)).item()
    x.grad = None

    before = ((3 * x - 1) ** 2).item()
    ((3 * x - 1) ** 2).backward()
    with torch.no_grad():
        x -= 0.01 * x.grad
    x.grad = None
    after = ((3 * x - 1) ** 2).item()
    print(f"5. 一步梯度下降: x={x.item():.4f}, loss {before:.4f} -> {after:.4f}")
    assert after < before
    print("第一课检查通过。请继续完成文件底部的实验。")


if __name__ == "__main__":
    main()

# 实验 A：将矩阵乘法换成逐元素乘法，思考如何调整 weights 的 shape。
# 实验 B：将 x 初值改为 1，先手算梯度，再相应修改断言验证答案。
# 实验 C：将步长 0.01 改为 0.2，预测 loss 是否下降，解释断言失败。
