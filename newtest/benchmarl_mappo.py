from dataclasses import dataclass

from benchmarl.algorithms import MappoConfig
from benchmarl.algorithms.mappo import Mappo
from benchmarl.models.mlp import Mlp, MlpConfig
import torch
from torchrl.modules import MLP, MultiAgentMLP


class LegacyAlignedMappo(Mappo):
    def process_batch(self, group, batch):
        done = batch.get(("next", "done"), None)
        if done is not None:
            batch.set(
                ("next", group, "terminated"),
                done.unsqueeze(-1).expand(*batch.get(group).shape, 1),
            )
        batch = super().process_batch(group, batch)
        key = (group, "advantage")
        advantage = batch.get(key)
        dimensions = tuple(range(advantage.ndim - 2))
        mean = advantage.mean(dim=dimensions, keepdim=True)
        std = advantage.std(dim=dimensions, unbiased=False, keepdim=True)
        batch.set(key, (advantage - mean) / (std + 1e-8))
        return batch


@dataclass
class LegacyAlignedMappoConfig(MappoConfig):
    @staticmethod
    def associated_class():
        return LegacyAlignedMappo


class LegacyCentralCritic(Mlp):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.mlp = MLP(
            in_features=self.input_features,
            out_features=self.n_agents,
            device=self.device,
            num_cells=kwargs["num_cells"],
            layer_class=kwargs["layer_class"],
            activation_class=kwargs["activation_class"],
            activation_kwargs=kwargs["activation_kwargs"],
            norm_class=kwargs["norm_class"],
            norm_kwargs=kwargs["norm_kwargs"],
        )

    def _forward(self, tensordict):
        inputs = torch.cat(
            [torch.flatten(tensordict.get(key), start_dim=-self.num_feature_dims) for key in self.in_keys],
            dim=-1,
        )
        tensordict.set(self.out_key, self.mlp(inputs).unsqueeze(-1))
        return tensordict


@dataclass
class LegacyCentralCriticConfig(MlpConfig):
    @staticmethod
    def associated_class():
        return LegacyCentralCritic


class LegacyActor(Mlp):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        action_size = self.output_features // 2
        self.mlp = MultiAgentMLP(
            n_agent_inputs=self.input_features,
            n_agent_outputs=action_size,
            n_agents=self.n_agents,
            centralised=False,
            share_params=self.share_params,
            device=self.device,
            num_cells=kwargs["num_cells"],
            layer_class=kwargs["layer_class"],
            activation_class=kwargs["activation_class"],
            activation_kwargs=kwargs["activation_kwargs"],
            norm_class=kwargs["norm_class"],
            norm_kwargs=kwargs["norm_kwargs"],
        )
        self.log_standard_deviation = torch.nn.Parameter(
            torch.zeros(1 if self.share_params else self.n_agents, action_size, device=self.device)
        )

    def _forward(self, tensordict):
        inputs = torch.cat(
            [torch.flatten(tensordict.get(key), start_dim=-self.num_feature_dims) for key in self.in_keys],
            dim=-1,
        )
        mean = self.mlp(inputs)
        log_std = self.log_standard_deviation.expand_as(mean)
        tensordict.set(self.out_key, torch.cat((mean, log_std), dim=-1))
        return tensordict


@dataclass
class LegacyActorConfig(MlpConfig):
    @staticmethod
    def associated_class():
        return LegacyActor