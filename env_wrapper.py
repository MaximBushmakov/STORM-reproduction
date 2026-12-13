import gymnasium

class LifeLossInfo(gymnasium.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.lives_info = None

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        current_lives_info = info["lives"]
        if current_lives_info < self.lives_info:
            info["life_loss"] = True
            self.lives_info = info["lives"]
        else:
            info["life_loss"] = False

        return observation, reward, terminated, truncated, info

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.lives_info = info["lives"]
        info["life_loss"] = False
        return observation, info


def make_env(config):
    env = gymnasium.make(config.env_name, full_action_space=False, render_mode="rgb_array", frameskip=1)
    env = gymnasium.wrappers.AtariPreprocessing(env, noop_max = 0, screen_size=config.image_size, grayscale_obs=False)
    env = LifeLossInfo(env)
    return env