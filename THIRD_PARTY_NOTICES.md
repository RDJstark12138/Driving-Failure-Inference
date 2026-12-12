# Third-party notices

- The reference modules in `algorithms/simulation/metadrive_overrides/` and the native IDM integration derive from MetaDrive 0.4.3. Its Apache 2.0 license is retained in [LICENSES/MetaDrive-Apache-2.0.txt](LICENSES/MetaDrive-Apache-2.0.txt). Existing attribution headers are preserved.
- Native planner execution uses an external HEAD checkout and its model assets. That checkout retains its original notices and installation requirements.
- NumPy, SciPy, PyTorch, TabPFN and Matplotlib are installed as dependencies and retain their upstream licenses. Model weights are supplied separately by the user.

The upstream MIT notice is reproduced in LICENSES/AutoDiagnose-original.txt. The original MIT terms remain in force for that material. The research-only terms in the [README](README.md#license) apply to the authors’ new contributions.

- The CaRL adapter calls the external `autonomousvision/CaRL` project at revision `2677d1477193ecb5eb41ad8d7e4eda78057fd8a9` under its [Civil-M license](https://github.com/autonomousvision/CaRL/blob/2677d1477193ecb5eb41ad8d7e4eda78057fd8a9/LICENSE). DriveRL, the reinforcement learning policy in the DriveZero framework, is an external dependency subject to its upstream terms. The target configurations identify the expected local artifacts and checksums.

The Rule Expert planner and interface originate from HEAD-Project/AutoOnboard (c4a93b937b83ea4a63b8a6e9d8bb59adf65f0065). The scoring code in evaluation/ originates from HEAD-Project/HEAD-Engine (994c9ac0da1aeb2d2c18438b69f353178dfbace8). The local module path in run.py is adapted. See LICENSES/AutoOnboard-original.txt and LICENSES/HEAD-Engine-original.txt. The 85-file nuplan-devkit subset retains its own notice and upstream file digests in evaluation/third_party/nuplan/. The full Apache 2.0 text is also included in LICENSES/. This source-code licence is separate from the terms for the nuPlan data.
