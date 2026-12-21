"""Backprop + gradient descent on ONE weight, by hand.

Model: pred = w * x. We want pred == target, so the "right" w is 3.
Run: python experiments/00_backprop_one_weight.py
"""

x, target = 2.0, 6.0
w, lr = 1.0, 0.1  # start with a wrong weight; lr = learning rate (step size)

for step in range(6):
    pred = w * x                      # 1. forward
    loss = (pred - target) ** 2       # 2. loss: how wrong?
    grad = 2 * (pred - target) * x    # 3. backward: dLoss/dw (chain rule)
    print(f"step {step}: w={w:.4f}  pred={pred:.4f}  loss={loss:.4f}  grad={grad:+.4f}")
    w = w - lr * grad                 # 4. update: step downhill

print(f"final w = {w:.4f} (target 3.0)")
