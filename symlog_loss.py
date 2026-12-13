import torch
import torch.nn as nn
import torch.nn.functional as F


class SymLogTwoHotLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        num_classes = config.num_classes
        upper_bound = config.symlog.upper_bound
        lower_bound = config.symlog.lower_bound

        self.num_classes = num_classes
        self.bin_length = (upper_bound - lower_bound) / (num_classes - 1)
        self.bins = torch.linspace(lower_bound, upper_bound, num_classes)
    
    def symlog(self, x):
        return torch.sign(x) * torch.log(1 + torch.abs(x))

    def symexp(self, x):
        return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)

    def forward(self, output, target):
        with torch.no_grad():
            target = self.symlog(target)

        index = torch.bucketize(target, self.bins)
        diff = target - self.bins[index-1]  # -1 to get the lower bound
        weight = diff / self.bin_length
        weight = torch.clamp(weight, 0, 1)
        weight = weight.unsqueeze(-1)

        target_prob = (1 - weight) * F.one_hot(index - 1, self.num_classes) + weight * F.one_hot(index, self.num_classes)

        loss = - target_prob * F.log_softmax(output, dim = -1)
        loss = loss.sum(dim = -1)
        return loss.mean()

    def decode(self, output):
        with torch.no_grad():
            target = self.symexp(F.softmax(output, dim=-1) @ self.bins)
        return target