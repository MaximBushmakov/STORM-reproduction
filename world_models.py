import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import OneHotCategorical, Normal
from einops import rearrange, repeat, reduce
from einops.layers.torch import Rearrange

from symlog_loss import SymLogTwoHotLoss



class AttentionBlockKVCache(nn.Module):

    class PositionwiseFeedForward(nn.Module):
        ''' A two-feed-forward-layer module '''

        def __init__(self, d_in, d_hid, dropout, layer_norm_eps):
            super().__init__()
            self.backbone = nn.Sequential(
                nn.Linear(d_in, d_hid),
                nn.ReLU(),
                nn.Linear(d_hid, d_in),
                nn.Dropout(dropout)
            )
            self.layer_norm = nn.LayerNorm(d_in, eps=layer_norm_eps)

        def forward(self, x):
            return self.layer_norm(x + self.backbone(x))

    def __init__(self, feat_dim, hidden_dim, num_heads, dropout, layer_norm_eps):
        super().__init__()
        self.causal_mask = nn.Transformer.generate_square_subsequent_mask(feat_dim)
        self.mha = nn.MultiheadAttention(embed_dim = feat_dim, num_heads = num_heads, dropout = dropout, bias = False, batch_first = True)
        self.pos_ffn = self.PositionwiseFeedForward(feat_dim, hidden_dim, dropout = dropout, layer_norm_eps=layer_norm_eps)

    def forward(self, q):
        output = self.mha(q, q, q, attn_mask = self.causal_mask, is_causal = True, need_weights = False)[0]
        output = self.pos_ffn(output)
        return output
    
    def forward_kv(self, q, kv):
        output = self.mha(q, kv, kv, need_weights = False)[0]
        output = self.pos_ffn(output)
        return output


class StochasticTransformerKVCache(nn.Module):

    class PositionalEncoding1D(nn.Module):
        def __init__(
            self,
            max_length: int,
            embed_dim: int
        ):
            super().__init__()
            self.max_length = max_length
            self.embed_dim = embed_dim

            self.pos_emb = nn.Embedding(self.max_length, embed_dim)

        def forward(self, feat):
            pos_emb = self.pos_emb(torch.arange(self.max_length, device=feat.device))
            pos_emb = repeat(pos_emb, "L D -> B L D", B=feat.shape[0])

            feat = feat + pos_emb[:, :feat.shape[1], :]
            return feat

        def forward_with_position(self, feat, position):
            assert feat.shape[1] == 1
            pos_emb = self.pos_emb(torch.arange(self.max_length, device=feat.device))
            pos_emb = repeat(pos_emb, "L D -> B L D", B=feat.shape[0])

            feat = feat + pos_emb[:, position:position+1, :]
            return feat

    def __init__(self, config):
        super().__init__()

        hidden_dim = config.transformer.hidden_dim

        self.action_dim = config.action_dim
        self.hidden_dim = hidden_dim

        # mix image_embedding and action
        self.stem = nn.Sequential(
            nn.Linear(config.latent.size + config.action_dim, hidden_dim, bias = False),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace = True),
            nn.Linear(hidden_dim, hidden_dim, bias = False),
            nn.LayerNorm(hidden_dim)
        )

        config = config.transformer
        self.position_encoding = self.PositionalEncoding1D(max_length = config.max_length, embed_dim = hidden_dim)
        self.layer_stack = nn.ModuleList([
            AttentionBlockKVCache(feat_dim = hidden_dim, hidden_dim = hidden_dim * 2, num_heads = config.num_heads,
                dropout = config.dropout, layer_norm_eps = config.layer_norm_eps)
            for _ in range(config.num_layers)
        ])
        self.layer_norm = nn.LayerNorm(hidden_dim, eps=config.layer_norm_eps)
    
    def forward(self, samples, action):
        action = F.one_hot(action.long(), self.action_dim).to(samples.dtype)
        feats = self.stem(torch.cat([samples, action], dim=-1))
        feats = self.position_encoding(feats)
        feats = self.layer_norm(feats)

        for layer in self.layer_stack:
            feats = layer(feats)

        return feats

    def reset_kv_cache_list(self, batch_size):
        self.kv_cache_list = []
        for layer in self.layer_stack:
            self.kv_cache_list.append(torch.zeros((batch_size, 0, self.hidden_dim)))

    def forward_with_kv_cache(self, samples, action):
        action = F.one_hot(action.long(), self.action_dim).to(samples.dtype)
        feats = self.stem(torch.cat([samples, action], dim=-1))
        feats = self.position_encoding.forward_with_position(feats, position=self.kv_cache_list[0].shape[1])
        feats = self.layer_norm(feats)

        for idx, layer in enumerate(self.layer_stack):
            self.kv_cache_list[idx] = torch.cat([self.kv_cache_list[idx], feats], dim=1)
            feats = layer.forward_kv(feats, self.kv_cache_list[idx])

        return feats


class EncoderBN(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()

        cur_channels = config.in_channels
        next_channels = config.stem_channels

        backbone = []
        for _ in range(config.stem_iterations):
            backbone += [
                nn.Conv2d(
                    in_channels = cur_channels,
                    out_channels = next_channels,
                    kernel_size = 4,
                    stride = 2,
                    padding = 1,
                    bias = False),
                nn.BatchNorm2d(next_channels),
                nn.ReLU(inplace=True)]

            cur_channels = next_channels
            next_channels *= 2

        self.backbone = nn.Sequential(*backbone)

    def forward(self, x):
        batch_size = x.shape[0]
        x = rearrange(x, "B L C H W -> (B L) C H W")
        x = self.backbone(x)
        x = rearrange(x, "(B L) C H W -> B L (C H W)", B = batch_size)
        return x


class DecoderBN(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()

        backbone = []

        cur_channels = config.in_channels
        next_channels = config.stem_channels

        backbone = []
        for _ in range(config.stem_iterations):
            backbone.append([
                nn.ConvTranspose2d(
                    in_channels = next_channels,
                    out_channels = cur_channels,
                    kernel_size = 4,
                    stride = 2,
                    padding = 1,
                    bias = False),
                nn.BatchNorm2d(cur_channels),
                nn.ReLU(inplace = True)])

            cur_channels = next_channels
            next_channels *= 2
        
        backbone = [
            nn.Linear(config.latent.size, config.out_size, bias = False),
            Rearrange('B L (C H W) -> (B L) C H W', C = config.out_channels, H = config.out_dim),
            nn.BatchNorm2d(config.out_channels),
            nn.ReLU(inplace = True)
        ] + sum(backbone[::-1], [])

        self.backbone = nn.Sequential(*backbone)

    def forward(self, sample):
        batch_size = sample.shape[0]
        obs_hat = self.backbone(sample)
        obs_hat = rearrange(obs_hat, "(B L) C H W -> B L C H W", B = batch_size)
        return obs_hat


class DistHead(nn.Module):
    '''
    Dist: abbreviation of distribution
    '''
    def __init__(self, config) -> None:
        super().__init__()

        self.latent_num = config.latent.num
        self.mixing_ratio = config.noise_ratio
        self.post_head = nn.Linear(config.out_size, config.latent.size)
        self.prior_head = nn.Linear(config.transformer.hidden_dim, config.latent.size)

    # uniform noise mixing
    def unimix(self, logits):
        target_dtype = logits.dtype
        probs = F.softmax(logits.to(torch.float32), dim = -1)
        mixed_probs = self.mixing_ratio * torch.ones_like(probs) / probs.shape[-1] + (1 - self.mixing_ratio) * probs
        logits = torch.log(mixed_probs).to(target_dtype)
        return logits

    def forward_post(self, x):
        logits = self.post_head(x)
        logits = rearrange(logits, "B L (K C) -> B L K C", K = self.latent_num)
        logits = self.unimix(logits)
        return logits

    def forward_prior(self, x):
        logits = self.prior_head(x)
        logits = rearrange(logits, "B L (K C) -> B L K C", K = self.latent_num)
        logits = self.unimix(logits)
        return logits


class RewardDecoder(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()

        hidden_dim = config.transformer.hidden_dim

        self.backbone = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, config.reward.num_classes),
        )

    def forward(self, feat):
        return self.backbone(feat)


class TerminationDecoder(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        
        hidden_dim = config.transformer.hidden_dim

        self.backbone = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, feat):
        return self.backbone(feat).squeeze(-1)


class MSELoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, obs_hat, obs):
        loss = torch.square(obs_hat.to(torch.float32) - obs.to(torch.float32))
        loss = reduce(loss, "B L C H W -> B L", "sum")
        return loss.mean().to(obs.dtype)


class CategoricalKLDivLossWithFreeBits(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.free_bits = config.kl_free_bits

    def forward(self, p_logits, q_logits):
        target_dtype = p_logits.dtype
        p_dist = OneHotCategorical(logits=p_logits.to(torch.float32))
        q_dist = OneHotCategorical(logits=q_logits.to(torch.float32))
        kl_div = torch.distributions.kl.kl_divergence(p_dist, q_dist)
        kl_div = reduce(kl_div, "B L D -> B L", "sum")
        kl_div = kl_div.mean()
        real_kl_div = kl_div
        kl_div = torch.max(torch.ones_like(kl_div) * self.free_bits, kl_div)
        return kl_div.to(target_dtype), real_kl_div.to(target_dtype)


class WorldModel(nn.Module):
    def __init__(self, config):
        super().__init__()

        config.out_dim = config.in_dim // (2 ** config.stem_iterations)
        out_dim = config.out_dim

        config.out_channels = config.stem_channels * (2 ** (config.stem_iterations - 1))
        out_channels = config.out_channels

        config.out_size = out_channels * out_dim * out_dim
        config.latent.size = config.latent.dim * config.latent.num

        self.latent_size = config.latent.size
        self.hidden_dim = config.transformer.hidden_dim

        self.dynamics_loss_coef = config.loss_coefs.dynamics
        self.representation_loss_coef = config.loss_coefs.representation
        self.grad_norm_clip = config.grad_norm_clip
        self.grad_scale = config.grad_scale

        self.encoder = EncoderBN(config)
        self.storm_transformer = StochasticTransformerKVCache(config)
        self.dist_head = DistHead(config)
        self.image_decoder = DecoderBN(config)
        self.reward_decoder = RewardDecoder(config)
        self.termination_decoder = TerminationDecoder(config)

        self.mse_loss_func = MSELoss()
        self.ce_loss = nn.CrossEntropyLoss()
        self.bce_with_logits_loss_func = nn.BCEWithLogitsLoss()
        self.symlog_twohot_loss_func = SymLogTwoHotLoss(config.reward)
        self.categorical_kl_div_loss = CategoricalKLDivLossWithFreeBits(config)
        self.optimizer = torch.optim.Adam(self.parameters(), lr = config.lr, eps = config.adam_eps)
    
    def straight_throught_gradient(self, logits):
        dist = OneHotCategorical(logits = logits, validate_args = False)
        sample = dist.sample() + dist.probs - dist.probs.detach()
        return sample

    def encode_obs(self, obs):
        if (len(obs.shape) == 4):
            obs = obs.unsqueeze(0)
        embedding = self.encoder(obs)
        post_logits = self.dist_head.forward_post(embedding)
        sample = self.straight_throught_gradient(post_logits)
        flattened_sample = rearrange(sample, "B L K C -> B L (K C)")
        return flattened_sample

    def calc_last_dist_feat(self, latent, action):
        dist_feat = self.storm_transformer(latent, action)
        last_dist_feat = dist_feat[:, -1:]
        prior_logits = self.dist_head.forward_prior(last_dist_feat)
        prior_sample = self.straight_throught_gradient(prior_logits)
        prior_flattened_sample = rearrange(prior_sample, "B L K C -> B L (K C)")
        return prior_flattened_sample, last_dist_feat

    def predict_next(self, last_flattened_sample, action, log_video=True):
        dist_feat = self.storm_transformer.forward_with_kv_cache(last_flattened_sample, action)
        prior_logits = self.dist_head.forward_prior(dist_feat)

        # decoding
        prior_sample = self.straight_throught_gradient(prior_logits)
        prior_flattened_sample = rearrange(prior_sample, "B L K C -> B L (K C)")
        obs_hat = (self.image_decoder(prior_flattened_sample)
            if log_video else None)
        reward_hat = self.reward_decoder(dist_feat)
        reward_hat = self.symlog_twohot_loss_func.decode(reward_hat)
        termination_hat = self.termination_decoder(dist_feat)
        termination_hat = termination_hat > 0

        return obs_hat, reward_hat, termination_hat, prior_flattened_sample, dist_feat
        

    def imagine_data(self, agent, sample_obs, sample_action,
        imagine_batch_size, imagine_batch_length, log_video, logger):

        latent_buffer = torch.zeros((imagine_batch_size, imagine_batch_length + 1, self.latent_size))
        hidden_buffer = torch.zeros((imagine_batch_size, imagine_batch_length + 1, self.hidden_dim))
        action_buffer = torch.zeros((imagine_batch_size, imagine_batch_length))
        reward_hat_buffer = torch.zeros((imagine_batch_size, imagine_batch_length))
        termination_hat_buffer = torch.zeros((imagine_batch_size, imagine_batch_length))

        obs_hat_list = []

        self.storm_transformer.reset_kv_cache_list(imagine_batch_size)
        # context
        context_latent = self.encode_obs(sample_obs)
        for i in range(sample_obs.shape[1]):  # context_length is sample_obs.shape[1]
            last_obs_hat, last_reward_hat, last_termination_hat, last_latent, last_dist_feat = self.predict_next(
                context_latent[:, i:i+1],
                sample_action[:, i:i+1],
                log_video=log_video
            )
        latent_buffer[:, 0:1] = last_latent
        hidden_buffer[:, 0:1] = last_dist_feat

        # imagine
        for i in range(imagine_batch_length):
            action = agent.sample(torch.cat([latent_buffer[:, i:i+1], hidden_buffer[:, i:i+1]], dim = -1))
            action_buffer[:, i:i+1] = action

            last_obs_hat, last_reward_hat, last_termination_hat, last_latent, last_dist_feat = self.predict_next(
                latent_buffer[:, i:i+1], action_buffer[:, i:i+1], log_video=log_video)

            latent_buffer[:, i+1:i+2] = last_latent
            hidden_buffer[:, i+1:i+2] = last_dist_feat
            reward_hat_buffer[:, i:i+1] = last_reward_hat
            termination_hat_buffer[:, i:i+1] = last_termination_hat
            if log_video:
                obs_hat_list.append(last_obs_hat[::imagine_batch_size//16])  # uniform sample vec_env

        if log_video:
            logger.log("Imagine/predict_video", torch.clamp(torch.cat(obs_hat_list, dim = 1), 0, 1).cpu().float().detach().numpy())

        return torch.cat([latent_buffer, hidden_buffer], dim = -1), action_buffer, reward_hat_buffer, termination_hat_buffer

    def update(self, obs, action, reward, termination, logger=None):
        self.train()

        # encoding
        embedding = self.encoder(obs)
        post_logits = self.dist_head.forward_post(embedding)
        sample = self.straight_throught_gradient(post_logits)
        flattened_sample = rearrange(sample, "B L K C -> B L (K C)")

        # decoding image
        obs_hat = self.image_decoder(flattened_sample)

        # transformer
        dist_feat = self.storm_transformer(flattened_sample, action)
        prior_logits = self.dist_head.forward_prior(dist_feat)
        # decoding reward and termination with dist_feat
        reward_hat = self.reward_decoder(dist_feat)
        termination_hat = self.termination_decoder(dist_feat)

        # env loss
        reconstruction_loss = self.mse_loss_func(obs_hat, obs)
        reward_loss = self.symlog_twohot_loss_func(reward_hat, reward)
        termination_loss = self.bce_with_logits_loss_func(termination_hat.to(torch.float32), termination.to(torch.float32))
        # dyn-rep loss
        dynamics_loss, dynamics_real_kl_div = self.categorical_kl_div_loss(post_logits[:, 1:].detach(), prior_logits[:, :-1])
        representation_loss, representation_real_kl_div = self.categorical_kl_div_loss(post_logits[:, 1:], prior_logits[:, :-1].detach())

        total_loss = (reconstruction_loss + reward_loss + termination_loss +
            self.dynamics_loss_coef * dynamics_loss + self.representation_loss_coef * representation_loss)

        # gradient descent
        total_loss *= self.grad_scale
        total_loss.backward()
        total_loss /= self.grad_scale
        for param in self.parameters():
            if (param.grad != None):
                param.grad /= self.grad_scale
                if (torch.isnan(param.grad).any() or torch.isinf(param.grad).any()):
                    param.grad = None
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm = self.grad_norm_clip)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none = True)

        if logger is not None:
            logger.log("WorldModel/reconstruction_loss", reconstruction_loss.item())
            logger.log("WorldModel/reward_loss", reward_loss.item())
            logger.log("WorldModel/termination_loss", termination_loss.item())
            logger.log("WorldModel/dynamics_loss", dynamics_loss.item())
            logger.log("WorldModel/dynamics_real_kl_div", dynamics_real_kl_div.item())
            logger.log("WorldModel/representation_loss", representation_loss.item())
            logger.log("WorldModel/representation_real_kl_div", representation_real_kl_div.item())
            logger.log("WorldModel/total_loss", total_loss.item())