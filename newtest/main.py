import math
import time
import torch

from vmas import make_env
from vmas.simulator.core import Agent, Landmark, Sphere, World
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.utils import Color

DEFAULT_EPISODE_STEPS = 1000
SHOW_VISION_RANGES = True


def penalty_scale_at_frame(frame: int, pretrain_frames: int, ramp_frames: int) -> float:
    """Return the sustainability-penalty multiplier for a training frame."""
    if pretrain_frames == 0 and ramp_frames == 0:
        return 1.0
    if frame <= pretrain_frames:
        return 0.0
    if ramp_frames == 0:
        return 1.0
    return min(1.0, (frame - pretrain_frames) / ramp_frames)


class Scenario(BaseScenario):
    # Setup the world and its agents/landmarks. Called once at env creation.
    def make_world(self, batch_dim: int, device: torch.device, **kwargs):
        # Environment config 

        # Predators
        self.n_predators = kwargs.pop("n_predators", 3)
        self.predator_speed = kwargs.pop("predator_speed", 1.0)
        self.predator_radius = kwargs.pop("predator_radius", 0.06)
        self.predator_vision_radius = kwargs.pop("vision_radius", 0.6) #

        # Prey
        self.max_prey = kwargs.pop("max_prey", 10)       # prey capacity
        self.init_prey = kwargs.pop("init_prey", 5)      # starting population
        self.spawn_interval = kwargs.pop("spawn_interval", 50)  # 5 seconds at dt=0.1
        self.spawn_radius = kwargs.pop("spawn_radius", 0.15)
        kwargs.pop("min_prey_to_spawn", None)  # Accept older checkpoint configs; no minimum is applied.
        self.prey_speed = kwargs.pop("prey_speed", 1.3)  # prey faster than predators
        self.prey_radius = kwargs.pop("prey_radius", 0.04)
        self.prey_vision_radius = kwargs.pop("prey_vision_radius", 0.5)

        # Arena
        self.arena = kwargs.pop("arena", 1.5)            # half-width of the square arena
        self.viewer_zoom = math.sqrt(self.arena + 2 * self.predator_radius + 0.2)

        # Reward config
        self.reward_mode = kwargs.pop("reward_mode", "eq1")  # "eq1" or "eq2"
        self.n_min = kwargs.pop("n_min", 2)              # sustainability threshold
        self.lam = kwargs.pop("lam", 0.05)               # eq1 per-step penalty
        self.alpha = kwargs.pop("alpha", 0.3)            # eq2 catch-reward scale
        self.p_ext = kwargs.pop("p_ext", 20.0)           # extinction penalty
        self.critical_catch_penalty = kwargs.pop("critical_catch_penalty", False)
        self.penalty_pretrain_frames = kwargs.pop("penalty_pretrain_frames", 0)
        self.penalty_ramp_frames = kwargs.pop("penalty_ramp_frames", 0)

        if self.max_prey <= 0 or not 0 <= self.init_prey <= self.max_prey:
            raise ValueError("init_prey must be between 0 and max_prey, and max_prey must be positive")
        if self.spawn_interval < 0:
            raise ValueError("spawn_interval must be non-negative")
        if self.spawn_radius < 0:
            raise ValueError("spawn_radius must be non-negative")
        if not 0 <= self.n_min <= self.max_prey:
            raise ValueError("n_min must be between 0 and max_prey")
        if self.lam < 0 or self.p_ext < 0:
            raise ValueError("Reward penalties must be non-negative")
        if self.penalty_pretrain_frames < 0 or self.penalty_ramp_frames < 0:
            raise ValueError("Penalty schedule frame counts must be non-negative")
        if self.reward_mode not in {"eq1", "eq2"}:
            raise ValueError(f"Unknown reward_mode {self.reward_mode}")
        if self.reward_mode == "eq2" and not 0 < self.alpha < 1:
            raise ValueError("alpha must be between 0 and 1 when using eq2")

        self.batch_dim = batch_dim
        self.device = device
        self.dt = 0.1
        self.training_frames = 0

        world = World(
            batch_dim,
            device,
            dt=self.dt,
            drag=0.25,
            x_semidim=self.arena,
            y_semidim=self.arena,
        )

        # Create predator agents
        for i in range(self.n_predators):
            predator = Agent(
                name=f"predator_{i}",
                collide=True,
                shape=Sphere(radius=self.predator_radius),
                u_multiplier=3.0,
                max_speed=self.predator_speed,
                color=Color.RED,
            )
            world.add_agent(predator)

        # Create prey landmarks (not agents, they are scripted)
        self.prey_landmarks = []
        for j in range(self.max_prey):
            prey = Landmark(
                name=f"prey_{j}",
                collide=False,
                movable=False,
                shape=Sphere(radius=self.prey_radius),
                color=Color.GREEN,
            )
            world.add_landmark(prey)
            self.prey_landmarks.append(prey)

        # Prey / episode state (batched)
        P = self.max_prey
        self.show_vision_ranges = kwargs.pop("show_vision_ranges", False)
        self.prey_pos = torch.zeros(batch_dim, P, 2, device=device)
        self.prey_vel = torch.zeros(batch_dim, P, 2, device=device)
        self.alive = torch.zeros(batch_dim, P, dtype=torch.bool, device=device)
        self.t = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.step_catches = torch.zeros(batch_dim, device=device)
        self.total_catches = torch.zeros(batch_dim, device=device)
        self.team_reward = torch.zeros(batch_dim, device=device)
        self.extinct = torch.zeros(batch_dim, dtype=torch.bool, device=device)

        return world

    # Reset on new episode
    def reset_world_at(self, env_index=None):
        def rand_pos(shape):
            return (torch.rand(*shape, 2, device=self.device) * 2 - 1) * (self.arena - 0.1)

        # Predators
        for agent in self.world.agents:
            agent.set_pos(rand_pos((1,))[0] if env_index is not None else rand_pos((self.batch_dim,)),
                          batch_index=env_index)

        # Prey
        idx = slice(None) if env_index is None else env_index
        n_envs = self.batch_dim if env_index is None else 1
        self.prey_pos[idx] = rand_pos((n_envs, self.max_prey)).reshape(self.prey_pos[idx].shape)
        self.prey_vel[idx] = 0.0
        alive = torch.zeros(n_envs, self.max_prey, dtype=torch.bool, device=self.device)
        alive[:, : self.init_prey] = True
        self.alive[idx] = alive.reshape(self.alive[idx].shape)

        self.t[idx] = 0
        self.step_catches[idx] = 0.0
        self.total_catches[idx] = 0.0
        self.team_reward[idx] = 0.0
        self.extinct[idx] = False
        self._sync_landmarks()

    # pre-step logic
    def pre_step(self):
        """Move prey and periodically repopulate empty slots before physics."""
        self.t += 1
        self._move_prey()
        self._repopulate_prey()
        self._sync_landmarks()

    def _repopulate_prey(self):
        """Spawn one prey near a random living parent when an interval elapses."""
        if self.spawn_interval == 0:
            return

        scheduled = self.t.remainder(self.spawn_interval) == 0
        n_alive = self.alive.sum(dim=1)
        should_spawn = (
            scheduled
            & (n_alive > 0)
            & (n_alive < self.max_prey)
        )
        env_indices = should_spawn.nonzero(as_tuple=False).flatten()
        if env_indices.numel() == 0:
            return

        alive_for_envs = self.alive[env_indices]
        parent_indices = torch.multinomial(alive_for_envs.float(), num_samples=1).squeeze(1)
        dead_slots = (~alive_for_envs).to(torch.int64).argmax(dim=1)
        parent_positions = self.prey_pos[env_indices, parent_indices]
        offsets = (torch.rand_like(parent_positions) * 2 - 1) * self.spawn_radius
        positions = (parent_positions + offsets).clamp(
            -self.arena + self.prey_radius,
            self.arena - self.prey_radius,
        )
        self.prey_pos[env_indices, dead_slots] = positions
        self.prey_vel[env_indices, dead_slots] = 0.0
        self.alive[env_indices, dead_slots] = True

    def post_step(self):
        """Detect captures, remove prey, compute the shared team reward."""
        pred_pos = torch.stack([a.state.pos for a in self.world.agents], dim=1)  # [B, n, 2]
        for agent in self.world.agents:
            if not torch.isfinite(agent.state.pos).all():
                raise RuntimeError(f"Invalid position: {agent.name}")

            if not torch.isfinite(agent.state.vel).all():
                raise RuntimeError(f"Invalid velocity: {agent.name}")
        
        d = torch.cdist(pred_pos, self.prey_pos)                                 # [B, n, P]
        hit = (d < (self.predator_radius + self.prey_radius)) & self.alive.unsqueeze(1)

        # Each prey can only be caught once per step; count catches per prey
        prey_caught = hit.any(dim=1)                      # [B, P]
        self.step_catches = prey_caught.sum(dim=1).float()  # [B]
        self.total_catches += self.step_catches
        self.alive = self.alive & ~prey_caught
        self._sync_landmarks()

        n_alive = self.alive.sum(dim=1).float()
        below = (n_alive < self.n_min).float()
        self.extinct = n_alive == 0
        penalty_scale = penalty_scale_at_frame(
            self.training_frames,
            self.penalty_pretrain_frames,
            self.penalty_ramp_frames,
        )

        if self.reward_mode == "eq1":
            r = self.step_catches - self.lam * penalty_scale * below
        elif self.reward_mode == "eq2":
            r = (1.0 - (1.0 - self.alpha) * penalty_scale * below) * self.step_catches
        else:
            raise ValueError(f"Unknown reward_mode {self.reward_mode}")
        if self.critical_catch_penalty:
            critical_catch = (n_alive + self.step_catches == 2) & (self.step_catches > 0)
            r = torch.where(critical_catch, -self.step_catches, r)
        self.team_reward = r - self.p_ext * penalty_scale * self.extinct.float()
        # All environments in this VMAS batch advance one frame together.
        self.training_frames += self.batch_dim

    # Prey logic
    def _move_prey(self):
        """Flee from the nearest predator (if seen), else wander. Prey are faster."""
        pred_pos = torch.stack([a.state.pos for a in self.world.agents], dim=1)  # [B, n, 2]
        d = torch.cdist(self.prey_pos, pred_pos)                                 # [B, P, n]
        nearest_d, nearest_i = d.min(dim=-1)                                     # [B, P]
        nearest_pos = torch.gather(
            pred_pos.unsqueeze(1).expand(-1, self.max_prey, -1, -1), 2,
            nearest_i[..., None, None].expand(-1, -1, 1, 2),
        ).squeeze(2)                                                             # [B, P, 2]

        away = self.prey_pos - nearest_pos
        away = away / (away.norm(dim=-1, keepdim=True) + 1e-6)
        wander = torch.randn_like(self.prey_pos)
        wander = wander / (wander.norm(dim=-1, keepdim=True) + 1e-6)
        previous_speed = self.prey_vel.norm(dim=-1, keepdim=True)
        previous_direction = self.prey_vel / (previous_speed + 1e-6)
        wander = torch.where(
            previous_speed > 1e-3,
            0.75 * previous_direction + 0.25 * wander,
            wander,
        )
        wander = wander / (wander.norm(dim=-1, keepdim=True) + 1e-6)
        sees_pred = (nearest_d < self.prey_vision_radius).unsqueeze(-1).float()

        # Push away from walls so prey don't get permanently pinned in corners
        wall_push = -self.prey_pos / self.arena * (self.prey_pos.abs() > 0.8 * self.arena).float()

        direction = sees_pred * (away + 0.5 * wander + wall_push) + (1 - sees_pred) * (0.3 * wander)
        direction = direction / (direction.norm(dim=-1, keepdim=True) + 1e-6)
        speed = self.prey_speed * (0.3 + 0.7 * sees_pred)  # slow wander, fast flee

        new_pos = self.prey_pos + direction * speed * self.dt
        new_pos = new_pos.clamp(-self.arena + self.prey_radius, self.arena - self.prey_radius)
        self.prey_vel = (new_pos - self.prey_pos) / self.dt
        self.prey_pos = torch.where(self.alive.unsqueeze(-1), new_pos, self.prey_pos)

    def _sync_landmarks(self):
        """Copy prey tensors to landmarks (dead prey are parked off-screen)."""
        off = torch.full_like(self.prey_pos, 10.0)
        pos = torch.where(self.alive.unsqueeze(-1), self.prey_pos, off)
        for j, lm in enumerate(self.prey_landmarks):
            lm.set_pos(pos[:, j], batch_index=None)

    # RL interface
    def observation(self, agent: Agent):
        """Own pos/vel, teammates' pos/vel (relative), visible prey (relative pos/vel
        per slot, zeroed if out of vision), and normalized global prey count."""
        own = [agent.state.pos, agent.state.vel]

        mates = []
        for other in self.world.agents:
            if other is agent:
                continue
            mates += [other.state.pos - agent.state.pos, other.state.vel - agent.state.vel]

        rel_pos = self.prey_pos - agent.state.pos.unsqueeze(1)          # [B, P, 2]
        rel_vel = self.prey_vel - agent.state.vel.unsqueeze(1)
        visible = self.alive & (rel_pos.norm(dim=-1) < self.predator_vision_radius)  # [B, P]
        vis = visible.unsqueeze(-1).float()
        prey_obs = torch.cat([rel_pos * vis, rel_vel * vis, vis], dim=-1).reshape(self.batch_dim, -1)

        pop = (self.alive.sum(dim=1, keepdim=True).float() / self.max_prey)
        obs = torch.cat(own + mates + [prey_obs, pop], dim=-1)

        if not torch.isfinite(obs).all():
            bad = ~torch.isfinite(obs)
            raise RuntimeError(
                f"NaN/Inf in observation for {agent.name}: "
                f"{obs[bad]}"
            )

        return obs

    def reward(self, agent: Agent):
        # Shared team reward, computed once in post_step()
        return self.team_reward

    def done(self):
        # Extinction ends the episode; time limit is handled by make_env(max_steps=...)
        return self.extinct

    def info(self, agent: Agent):
        n_alive = self.alive.sum(dim=1).float()
        predator_positions = torch.stack([item.state.pos for item in self.world.agents], dim=1)
        distances = torch.cdist(predator_positions, self.prey_pos)
        distances = distances.masked_fill(~self.alive.unsqueeze(1), float("inf"))
        nearest_distances = distances.min(dim=-1).values
        hunt_potential = torch.where(
            self.alive.any(dim=-1, keepdim=True),
            -nearest_distances / self.arena,
            0.0,
        )
        agent_index = self.world.agents.index(agent)
        central_state = torch.cat(
            [
                predator_positions.flatten(start_dim=1),
                torch.stack([item.state.vel for item in self.world.agents], dim=1).flatten(start_dim=1),
                self.prey_pos.flatten(start_dim=1),
                self.prey_vel.flatten(start_dim=1),
                self.alive.float().flatten(start_dim=1),
            ],
            dim=-1,
        )
        return {
            "n_alive": n_alive,
            "pop_ratio": n_alive / self.max_prey,
            "step_catches": self.step_catches,
            "total_catches": self.total_catches,
            "extinct": self.extinct.float(),
            "hunt_potential": hunt_potential[:, agent_index],
            "central_state": central_state,
        }

    def extra_render(self, env_index: int = 0):
        if not self.show_vision_ranges:
            return []

        from vmas.simulator import rendering

        geoms = []
        angles = torch.linspace(0, 2 * torch.pi, 49)[:-1]

        def add_range_circle(position, radius, color):
            circle = rendering.PolyLine(
                [
                    (radius * torch.cos(angle).item(), radius * torch.sin(angle).item())
                    for angle in angles
                ],
                close=True,
            )
            circle.set_color(*color.value, alpha=0.85)
            circle.set_linewidth(1.5)
            transform = rendering.Transform()
            transform.set_translation(*position.detach().cpu().tolist())
            circle.add_attr(transform)
            geoms.append(circle)

        for predator in self.world.agents:
            add_range_circle(
                predator.state.pos[env_index],
                self.predator_vision_radius,
                Color.RED,
            )

        for prey_index in self.alive[env_index].nonzero(as_tuple=False).flatten().tolist():
            add_range_circle(
                self.prey_pos[env_index, prey_index],
                self.prey_vision_radius,
                Color.GREEN,
            )

        return geoms
# visual demo
if __name__ == "__main__":
    device = "cpu"
    num_envs = 1
    env = make_env(
        scenario=Scenario(),
        num_envs=num_envs,
        device=device,
        continuous_actions=True,
        max_steps=DEFAULT_EPISODE_STEPS,
        seed=0,
        spawn_interval=50,
        spawn_radius=0.15,
        show_vision_ranges=SHOW_VISION_RANGES,
    )
    obs = env.reset()
    env.scenario.alive[0, -1] = False
    env.scenario._sync_landmarks()
    previous_alive = int(env.scenario.alive[0].sum().item())
    print(
        "Spawning demo: starts with {}/{} prey; a prey can respawn at step {}.".format(
            previous_alive, env.scenario.max_prey, env.scenario.spawn_interval
        )
    )
    print("Prey respawn every 5 simulated seconds when at least one prey remains.")
    print("Close the window to stop the simulation.")
    env.render()
    window = env.viewer.window

    from pyglet.event import EVENT_HANDLED

    def request_window_close():
        window.has_exit = True
        return EVENT_HANDLED

    window.on_close = request_window_close

    time.sleep(2.0)
    step = 0
    total_r = torch.zeros(num_envs)
    target_actions = [torch.zeros(num_envs, 2) for _ in range(env.n_agents)]
    smooth_actions = [torch.zeros_like(action) for action in target_actions]
    try:
        while not window.has_exit:
            if step % 12 == 0:
                target_actions = [
                    torch.rand(num_envs, 2) * 2 - 1 for _ in range(env.n_agents)
                ]
            smooth_actions = [
                current * 0.8 + target * 0.2
                for current, target in zip(smooth_actions, target_actions)
            ]
            obs, rews, dones, infos = env.step(smooth_actions)
            total_r += rews[0]
            env.render()

            if window.has_exit:
                break
            time.sleep(0.1)

            alive = int(infos[0]["n_alive"][0].item())
            if alive > previous_alive:
                print(f"step {step + 1}: prey respawned ({previous_alive} -> {alive} alive)")
            elif alive < previous_alive:
                caught = int(infos[0]["step_catches"][0].item())
                print(f"step {step + 1}: {caught} prey caught ({previous_alive} -> {alive} alive)")
            previous_alive = alive

            if dones.any():
                env.reset_at(0)
                total_r.zero_()
                previous_alive = int(env.scenario.alive[0].sum().item())
            if step % 50 == 0:
                print(f"step {step:3d} | alive {infos[0]['n_alive'].tolist()} | "
                      f"total reward {total_r.mean():.2f}")
            step += 1
    finally:
        env.viewer.close()