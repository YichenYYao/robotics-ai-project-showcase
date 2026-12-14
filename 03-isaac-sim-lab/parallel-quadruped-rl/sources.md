# Sources and licenses

- Isaac Lab repository: https://github.com/isaac-sim/IsaacLab — upstream project source identifies BSD-3-Clause; this run uses commit `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`.
- RSL-RL: https://github.com/leggedrobotics/rsl_rl — PPO implementation; upstream BSD-3-Clause.
- Unitree Go2 task asset reference: `Robots/Unitree/Go2/go2.usd` via Isaac Lab/NVIDIA asset server. Loaded for the local simulation only. The USD and meshes are not included in this handoff because redistribution rights were not verified.
- Isaac Sim: https://docs.isaacsim.omniverse.nvidia.com/ — application and asset terms apply.

Execution mode: open-source task reproduction, PPO training from scratch, simulation. No real robot or external dataset was used. The evaluation rollout was generated from this run’s checkpoint; it is not a pretrained policy.
