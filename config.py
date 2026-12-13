import torch

# commented fields are calculated during training

class config:

    run_id = 0
    env_name = 'ALE/ChopperCommand-v5'
    # action_dim = 18
    image_size = 64
    device = 'cuda'
    dtype = torch.float16

    class train:
        warmup_steps = 1024
        max_steps = 102000
        replay_buffer_size = 100000
        class batch:
            size = 16
            length = 64
        class imagine:
            context_length = 8
            class batch:
                size = 1024
                length = 16
        save_every_steps = 2500
    
    class test:
        num_episodes = 20

    class models:
        class reward:
            num_classes = 255
            class symlog:
                lower_bound = -20
                upper_bound = 20
        class latent:
            num = 32
            dim = 32
            # size = num * dim
        class world:
            in_channels = 3
            noise_ratio = 0.01
            stem_channels = 32
            stem_iterations = 4
            # out_dim = image_size / 2^stem_iterations
            # out_channels = stem_chennels * 2^(stem_iterations - 1)
            # out_size = out_channels * out_dim^2
            kl_free_bits = 1
            class loss_coefs:
                dynamics = 0.5
                representation = 0.1
            class transformer:
                max_length = 64
                hidden_dim = 512
                num_layers = 2
                num_heads = 8
                dropout = 0.1
                layer_norm_eps = 1e-6
            lr = 1e-4
            adam_eps = 1e-5
            grad_norm_clip = 1e2
            grad_scale = 1e1

        class agent:
            num_layers = 2
            hidden_dim = 512
            # feat_dim = latent.size + action_dim
            class coefs:
                discount = 0.985
                eligibity = 0.95
                entropy = 3E-4
            ema_decay = 0.99
            norm_ratio_percentile = 0.05
            lr = 3e-5
            adam_eps = 1e-5
            param_decay = 0.98
            grad_norm_clip = 1e2
            grad_scale = 1e2