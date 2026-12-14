# Sources and licensing

- **SAM 2.1 code and checkpoints** — Meta Research, <https://github.com/facebookresearch/sam2>, Apache-2.0. Exact git revision and checkpoint SHA-256 are recorded in `environment.json`. Official Base+ checkpoint: <https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt>. The Base+ checkpoint is an official model asset; the model weights are not copied into the portfolio export.
- **CARLA simulator** — CARLA 0.9.15, Town10HD_Opt frame captured by this portfolio's own CARLA route-planning run `route-astar-02`. CARLA code is MIT; CARLA assets are CC-BY according to the upstream project license summary. Credit CARLA and preserve attribution when redistributing rendered frames.
- **Input file** — reused from this portfolio's `04-carla/route-planning/runs/route-astar-02/camera-samples/frame-03.png` simulator output; no external image dataset is used.
- **Project code** — authored for this portfolio. Runtime packages and upstream versions are recorded in `environment.json` and `requirements.txt`.
