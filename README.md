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
## Key Results
- Imagined-to-real reward ratio reaches ~50× at 500k steps on AntMaze-Medium-Diverse
- KL collapse precedes exploitation onset by ~50k steps (r=−0.91, p<0.001)
- THICK reduces gap ~3.7× but does not eliminate the underlying mechanism
## Paper & Demo
- Paper: [Zenodo](https://zenodo.org/records/15046969)
- Demo: [HuggingFace Space](https://huggingface.co/spaces/Arka04bro/dreamerv3-exploitation-gap)
