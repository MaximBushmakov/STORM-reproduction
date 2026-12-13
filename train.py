import gymnasium
import ale_py

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

import os
from einops import rearrange
from collections import deque

from config import config
from logger import Logger

import tqdm

from env_wrapper import make_env
from replay_buffer import ReplayBuffer
from agents import ActorCriticAgent
from world_models import WorldModel

def build_world_model(config):
    config_w = config.models.world
    config_w.action_dim = config.action_dim
    config_w.in_dim = config.image_size
    config_w.reward = config.models.reward
    config_w.latent = config.models.latent
    config_w.action_dim = config.action_dim
    return torch.compile(WorldModel(config_w))

def build_agent(config):
    config_a = config.models.agent
    config_a.feat_dim = (config.models.latent.dim * config.models.latent.num +
        config.models.world.transformer.hidden_dim)
    config_a.reward = config.models.reward
    config_a.action_dim = config.action_dim
    return torch.compile(ActorCriticAgent(config_a))

import warnings
warnings.filterwarnings('ignore')

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

torch.set_default_device(config.device)
torch.set_default_dtype(config.dtype)

os.makedirs(f"logs/{config.run_id}", exist_ok=True)
logger = Logger(path=f"logs/{config.run_id}/")

env = make_env(config)
config.action_dim = env.action_space.n

world_model = build_world_model(config)
agent = build_agent(config)

replay_buffer = ReplayBuffer(
    size = config.train.replay_buffer_size,
    obs_shape = (config.image_size, config.image_size, 3),
    device = config.device)

os.makedirs(f"checkpoints/", exist_ok=True)
os.makedirs(f"checkpoints/{config.run_id}", exist_ok=True)

# collect initial trajectories
current_obs, current_info = env.reset()
for total_steps in tqdm.trange(config.train.warmup_steps):
    action = env.action_space.sample()
    obs, reward, done, truncated, info = env.step(action)
    replay_buffer.append(current_obs, action, reward, done | info["life_loss"])
    current_obs = obs

# reset envs and variables
sum_reward = 0
current_obs, current_info = env.reset()
context_obs = deque(maxlen=16)
context_action = deque(maxlen=16)

# train
for total_steps in tqdm.trange(config.train.warmup_steps, config.train.max_steps):
    # sample
    if len(context_action) == 0:
        action = np.array((env.action_space.sample(),))
    else:
        world_model.eval()
        agent.eval()
        with torch.no_grad():
            context_latent = world_model.encode_obs(torch.cat(list(context_obs), dim = 1))
            model_context_action = torch.from_numpy(np.stack(list(context_action), axis = 1)).to(config.device)
            prior_flattened_sample, last_dist_feat = world_model.calc_last_dist_feat(context_latent, model_context_action)
            action = agent.sample_as_env_action(torch.cat([prior_flattened_sample, last_dist_feat], dim = -1))

    context_obs.append(rearrange(torch.tensor(current_obs).to(config.device), "H W C -> 1 1 C H W") / 255)
    context_action.append(action)
    action = action[0]
        
    obs, reward, done, truncated, info = env.step(action)
    sum_reward += reward

    replay_buffer.append(current_obs, action, reward, done | info["life_loss"])
    current_obs = obs

    if done | truncated:
        logger.log(f"sample/{config.env_name}_reward", sum_reward)
        logger.log(f"sample/{config.env_name}_episode_steps", current_info["episode_frame_number"] // 4)  # framskip=4
        logger.log("replay_buffer/length", len(replay_buffer))
        sum_reward = 0
        current_obs, current_info = env.reset()
        context_obs.clear()
        context_action.clear()
    
    current_info = info

    # train world model
    obs, action, reward, termination = replay_buffer.sample(config.train.batch.size, config.train.batch.length)
    obs = obs.to(config.dtype)
    world_model.update(obs, action, reward, termination, logger=logger)

    # train agent
    log_video = total_steps % config.train.save_every_steps == 0

    world_model.eval()
    agent.eval()
    with torch.no_grad():
        sample_obs, sample_action, sample_reward, sample_termination = replay_buffer.sample(
            config.train.imagine.batch.size, config.train.imagine.context_length)
        latent, action, reward_hat, termination_hat = world_model.imagine_data(
            agent, sample_obs, sample_action,
            imagine_batch_size=config.train.imagine.batch.size,
            imagine_batch_length=config.train.imagine.batch.length,
            log_video=log_video,
            logger=logger
        )

    agent.update(
        latent=latent, action=action,
        old_logprob=None, old_value=None,
        reward=reward_hat, termination=termination_hat,
        logger=logger
    )

    # save model
    if total_steps % config.train.save_every_steps == 0:
        torch.save(world_model.state_dict(), f"checkpoints/{config.run_id}/world_model_{total_steps}.pth")
        torch.save(agent.state_dict(), f"checkpoints/{config.run_id}/agent_{total_steps}.pth")