from dataclasses import dataclass

from benchmarl.algorithms import IppoConfig
from benchmarl.algorithms.ippo import Ippo


class LegacyAlignedIppo(Ippo):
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
class LegacyAlignedIppoConfig(IppoConfig):
    @staticmethod
    def associated_class():
        return LegacyAlignedIppo