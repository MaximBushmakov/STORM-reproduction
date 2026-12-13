import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as distributions
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
import copy

from symlog_loss import SymLogTwoHotLoss
from utils import EMAScalar


class ActorCriticAgent(nn.Module):
    def __init__(self, config) -> None:

        self.config = config

        hidden_dim = config.hidden_dim

        super().__init__()
        coefs = config.coefs
        self.discount = coefs.discount
        self.eligibity = coefs.eligibity
        self.entropy = coefs.entropy

        self.symlog_twohot_loss = SymLogTwoHotLoss(config.reward)

        actor = [
            nn.Linear(config.feat_dim, hidden_dim, bias = False),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        ]
        for i in range(config.num_layers - 1):
            actor += [
                nn.Linear(hidden_dim, hidden_dim, bias = False),
                nn.LayerNorm(hidden_dim),
                nn.ReLU()
            ]
        self.actor = nn.Sequential(
            *actor,
            nn.Linear(hidden_dim, config.action_dim)
        )

        critic = [
            nn.Linear(config.feat_dim, hidden_dim, bias = False),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        ]
        for i in range(config.num_layers - 1):
            critic.extend([
                nn.Linear(hidden_dim, hidden_dim, bias = False),
                nn.LayerNorm(hidden_dim),
                nn.ReLU()
            ])

        self.critic = nn.Sequential(
            *critic,
            nn.Linear(hidden_dim, config.reward.num_classes)
        )
        self.slow_critic = copy.deepcopy(self.critic)

        self.lowerbound_ema = EMAScalar(decay = config.ema_decay)
        self.upperbound_ema = EMAScalar(decay = config.ema_decay)
        self.norm_ratio_percentile = config.norm_ratio_percentile

        self.param_decay = config.param_decay
        self.grad_norm_clip = config.grad_norm_clip
        self.grad_scale = config.grad_scale

        self.optimizer = torch.optim.Adam(self.parameters(), lr = config.lr, eps = config.adam_eps)
        

    @torch.no_grad()
    def sample(self, latent):
        self.eval()
        logits = self.actor(latent)
        dist = distributions.Categorical(logits=logits)
        action = dist.sample()
        return action

    def sample_as_env_action(self, latent):
        action = self.sample(latent)
        return action.detach().cpu().squeeze(-1).numpy()


    def update(self, latent, action, old_logprob, old_value, reward, termination, logger):

        self.train()
        logits = self.actor(latent)
        raw_value = self.critic(latent)
        dist = distributions.Categorical(logits=logits[:, :-1])
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        # decode value, calc lambda return
        def calc_lambda_return(rewards, values, termination):
            # Invert termination to have 0 if the episode ended and 1 otherwise
            inv_termination = (termination * -1) + 1

            batch_size, batch_length = rewards.shape[:2]
            G = torch.zeros((batch_size, batch_length+1))
            G[:, -1] = values[:, -1]
            for t in reversed(range(batch_length)):  # with last bootstrap
                G[:, t] = (
                    rewards[:, t] +
                    self.discount * inv_termination[:, t] * (1 - self.eligibity) * values[:, t] +
                    self.discount * inv_termination[:, t] * self.eligibity * G[:, t + 1])
            return G[:, :-1]

        with torch.no_grad():
            slow_value = self.slow_critic(latent)
            slow_value = self.symlog_twohot_loss.decode(slow_value)
        slow_lambda_return = calc_lambda_return(reward, slow_value, termination)
        value = self.symlog_twohot_loss.decode(raw_value)
        lambda_return = calc_lambda_return(reward, value, termination)

        # update value function with slow critic regularization
        value_loss = self.symlog_twohot_loss(raw_value[:, :-1], lambda_return.detach())
        slow_value_regularization_loss = self.symlog_twohot_loss(raw_value[:, :-1], slow_lambda_return.detach())


        def percentile(x, percentage):
            flat_x = torch.flatten(x)
            kth = int(percentage * len(flat_x))
            per = torch.kthvalue(flat_x, kth).values
            return per
        lower_bound = self.lowerbound_ema(percentile(lambda_return, self.norm_ratio_percentile))
        upper_bound = self.upperbound_ema(percentile(lambda_return, 1 - self.norm_ratio_percentile))
        S = upper_bound-lower_bound
        norm_ratio = torch.max(torch.ones(1), S)  # max(1, S) in the paper
        norm_advantage = (lambda_return-value[:, :-1]) / norm_ratio
        policy_loss = -(log_prob * norm_advantage.detach()).mean()
        entropy_loss = entropy.mean()

        loss = policy_loss + value_loss + slow_value_regularization_loss - self.entropy * entropy_loss

        # gradient descent
        loss *= self.grad_scale
        loss.backward()
        loss /= self.grad_scale
        for param in self.parameters():
            if (param.grad != None):
                param.grad /= self.grad_scale
                if (torch.isnan(param.grad).any() or torch.isinf(param.grad).any()):
                    param.grad = None
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm = self.grad_norm_clip)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none = True)


        with torch.no_grad():
            for slow_param, param in zip(self.slow_critic.parameters(), self.critic.parameters()):
                slow_param.data.copy_(slow_param.data * self.param_decay + param.data * (1 - self.param_decay))

        logger.log('ActorCritic/policy_loss', policy_loss.item())
        logger.log('ActorCritic/value_loss', value_loss.item())
        logger.log('ActorCritic/entropy_loss', entropy_loss.item())
        logger.log('ActorCritic/S', S.item())
        logger.log('ActorCritic/norm_ratio', norm_ratio.item())
        logger.log('ActorCritic/total_loss', loss.item())