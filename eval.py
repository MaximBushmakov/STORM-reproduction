import os
from glob import glob
from env_wrapper import make_env
from config import config

import warnings
warnings.filterwarnings('ignore')

# torch.backends.cuda.matmul.allow_tf32 = True
# torch.backends.cudnn.allow_tf32 = True

torch.set_default_device(config.device)
torch.set_default_dtype(config.dtype)

from train import build_world_model, build_agent

world_model = build_world_model(config)
agent = build_agent(config)

pathes = glob(f"checkpoint/{config.run_id}/world_model_*.pth")
steps = [int(path.split("_")[-1].split(".")[0]) for path in pathes]
steps.sort()
steps = steps[-1:]
print(steps)
results = []
for step in tqdm(steps):
    world_model.load_state_dict(torch.load(f"checkpoint/{config.run_id}/world_model_{step}.pth"))
    agent.load_state_dict(torch.load(f"checkpoint/{config.run_id}/agent_{step}.pth"))

    world_model.eval()
    agent.eval()
    env = make_env(config)
    sum_reward = 0
    obs, info = env.reset()
    context_obs = deque(maxlen=16)
    context_action = deque(maxlen=16)

    final_rewards = []
    while True:
        with torch.no_grad():
            if len(context_action) == 0:
                action = env.action_space.sample()
            elif len(context_action) == 1:
                context_latent = world_model.encode_obs(torch.cat(list(context_obs), dim=1))
                model_context_action = torch.from_numpy(np.stack(list(context_action), axis=1)).to(config.device)
                prior_flattened_sample, last_dist_feat = world_model.calc_last_dist_feat(context_latent, model_context_action)
                action = agent.sample_as_env_action(torch.cat([prior_flattened_sample, last_dist_feat], dim=-1))

        context_obs.append(rearrange(torch.from_numpy(obs).to(config.device), "B H W C -> B 1 C H W")/255)
        context_action.append(action)

        obs, reward, done, truncated, info = env.step(action)

        if done | truncated:
            final_rewards.append(sum_reward)
            sum_reward = 0
            if len(final_rewards) == config.test.num_episode:
                break

        sum_reward += reward

    results.append([step, np.mean(final_rewards)])


os.makedirs(f"eval/", exist_ok=True)

with open(f"eval/{config.run_id}.csv", "w") as fout:
    fout.write("step, episode_avg_return\n")
    for step, episode_avg_return in results:
        fout.write(f"{step},{episode_avg_return}\n")