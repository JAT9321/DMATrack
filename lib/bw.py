import torch

input = torch.ones([2, 2], requires_grad=True)
w1 = torch.tensor(2.0, requires_grad=True)
w2 = torch.tensor(3.0, requires_grad=True)
w3 = torch.tensor(4.0, requires_grad=True)

l1 = input * w1

loss = l1.mean()

loss.backward(retain_graph=True)
grad, = torch.autograd.grad(loss, w1, retain_graph=True)
print(grad)

k = 12 * w1 * w2 - loss * 10
grad, = torch.autograd.grad(k, w1)
print(grad)
