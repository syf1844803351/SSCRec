# SSCRec

This repository contains the implementation of **SSCRec**, a sequential recommendation model that combines semantic IDs and collaborative-filtering IDs.

<div align="center">
<img src="asset/model.png" alt="SSCRec model overview"/>
</div>

## Quick Start

Run the following command to train SSCRec on a specified category:

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --category=Sports_and_Outdoors
```

Available categories:

- `Sports_and_Outdoors`
- `Beauty`
- `Toys_and_Games`
- `CDs_and_Vinyl`

The datasets are downloaded automatically after a `category` is specified. Hyperparameters can be passed on the command line or configured in:

- `genrec/default.yaml`
- `genrec/datasets/AmazonReviews2014/config.yaml`
- `genrec/models/SSCRec/config.yaml`

## Reproduction

### Sports and Outdoors

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --category=Sports_and_Outdoors \
    --lr=0.003 \
    --temperature=0.03 \
    --use_semantic_id=True \
    --use_cf_id=True \
    --semantic_quantizer=prq \
    --sem_prq_groups=2 \
    --sem_prq_num_layers=4 \
    --cf_quantizer=prq \
    --cf_prq_groups=8 \
    --cf_prq_num_layers=3 \
    --align_loss_weight=0.01 \
    --num_beams=100 \
    --n_edges=30 \
    --propagation_steps=5
```

### Beauty

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --category=Beauty \
    --lr=0.01 \
    --temperature=0.03 \
    --use_semantic_id=True \
    --use_cf_id=True \
    --semantic_quantizer=prq \
    --sem_prq_groups=8 \
    --sem_prq_num_layers=4 \
    --cf_quantizer=prq \
    --cf_prq_groups=4 \
    --cf_prq_num_layers=2 \
    --align_loss_weight=0.003 \
    --num_beams=20 \
    --n_edges=200 \
    --propagation_steps=3
```

### Toys and Games

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --category=Toys_and_Games \
    --lr=0.01 \
    --temperature=0.03 \
    --use_semantic_id=True \
    --use_cf_id=True \
    --semantic_quantizer=prq \
    --sem_prq_groups=8 \
    --sem_prq_num_layers=2 \
    --cf_quantizer=prq \
    --cf_prq_groups=4 \
    --cf_prq_num_layers=3 \
    --align_loss_weight=0.003 \
    --num_beams=200 \
    --n_edges=20 \
    --propagation_steps=3
```

## Evaluation

Use `--do_eval=True` with a compatible checkpoint. For example:

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
    --category=Beauty \
    --use_semantic_id=True \
    --use_cf_id=True \
    --semantic_quantizer=prq \
    --sem_prq_groups=8 \
    --sem_prq_num_layers=4 \
    --cf_quantizer=prq \
    --cf_prq_groups=4 \
    --cf_prq_num_layers=2 \
    --num_beams=200 \
    --n_edges=20 \
    --propagation_steps=3 \
    --do_eval=True \
    --checkpoint="ckpt/B_semPRQ_G8_L4_cfPRQ_G4_L2_A0.003_lr0.01_e3f017.pth"
```

## Acknowledgements

SSCRec is derived from the open-source implementation of [RPG: Generating Long Semantic IDs in Parallel for Recommendation](https://arxiv.org/abs/2506.05781). Please retain the original attribution and cite the source work when using this derivative project:

```bibtex
@inproceedings{hou2025rpg,
  title={Generating Long Semantic IDs in Parallel for Recommendation},
  author={Yupeng Hou and Jiacheng Li and Ashley Shin and Jinsung Jeon and Abhishek Santhanam and Wei Shao and Kaveh Hassani and Ning Yao and Julian McAuley},
  booktitle={{KDD}},
  year={2025}
}
```

## Contact

Please open a GitHub issue for questions, bug reports, or feature requests.

## License

SSCRec is distributed under the CC BY-NC 4.0 license in [LICENSE.md](LICENSE.md). The original copyright and attribution notices remain applicable to the portions derived from the upstream project.
