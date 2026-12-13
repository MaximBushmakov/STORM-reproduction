import torch
from einops import rearrange

class ReplayBuffer():
    def __init__(self, size, obs_shape, device='cpu') -> None:

        self.size = size
        self.length = 0
        self.head = -1
        self.device = device

        self.obs = torch.empty(
            (size, *obs_shape), dtype=torch.uint8,
            requires_grad=False, device = self.device)
        self.state = {
            array_name: torch.empty(
                (size), dtype = array_type,
                requires_grad = False, device = self.device)
            for (array_name, array_type) in (
                ('action', torch.int32),
                ('reward', torch.float32),
                ('termination', torch.bool))
            }
        
    def __len__(self):
        return self.length

    @torch.no_grad()
    def sample(self, batch_size, length):
        ind = torch.randint(0, self.length + 1 - length, size = (batch_size,))

        obs = torch.stack([self.obs[i : i + length] for i in ind], dim = 0).to(torch.get_default_dtype()) / 255

        state = {}
        for name, array in self.state.items():
            state[name] = torch.stack([array[i : i + length] for i in ind], dim = 0).to(torch.get_default_dtype())

        obs = rearrange(obs, "B T H W C -> B T C H W")

        return obs, state['action'], state['reward'], state['termination']

    def append(self, obs, action, reward, termination):
        self.head = (self.head + 1) % self.size
        
        self.obs[self.head] = torch.from_numpy(obs)
        self.state['action'][self.head] = action
        self.state['reward'][self.head] = reward
        self.state['termination'][self.head] = termination

        self.length += self.length < self.size