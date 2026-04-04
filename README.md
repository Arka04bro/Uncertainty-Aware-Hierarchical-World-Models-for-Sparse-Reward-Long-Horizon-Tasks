## When the World Model Lies: Exploitation Gap in DreamerV3

This repo contains the experimental infrastructure for the paper 
"When the World Model Lies: Measuring and Characterising Reward 
Exploitation in DreamerV3 under Sparse Feedback" (Khassanov, 2026).

Key additions over base dreamerv3-torch:
- 4 new exploitation metrics in WorldModel.loss()
- AntMaze environment wrapper
- KL-scheduled β annealing (Strategy S1)
- Ensemble reward uncertainty penalty (Strategy S2)
- Gap-triggered replay prioritisation (Strategy S3)
