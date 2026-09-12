import torch

from src.model import UniEduRecModel
from src.training.trainer import Trainer


def _batch(B=4):
    return {
        "user_id": torch.randint(1, 10, (B,)),  # num_users=10
        "candidate_qid": torch.randint(1, 20, (B,)),
        "label": torch.randint(0, 2, (B,)).float(),
        "q_ids": torch.randint(1, 20, (B, 5)),
        "q_correct": torch.randint(0, 2, (B, 5)),
        "l_ids": torch.randint(1, 10, (B, 3)),
        "e_ids": torch.randint(1, 10, (B, 2)),
        "q_len": torch.full((B,), 5, dtype=torch.long),
        "l_len": torch.full((B,), 3, dtype=torch.long),
        "e_len": torch.full((B,), 2, dtype=torch.long),
    }


def test_checkpoint_roundtrip(tmp_path):
    model = UniEduRecModel(20, 10, 10, 10)
    trainer = Trainer(model, seed=0)
    trainer.train_step(_batch())  # 更新一次权重

    path = tmp_path / "ckpt.pt"
    trainer.save_checkpoint(path, epoch=3)

    model2 = UniEduRecModel(20, 10, 10, 10)
    trainer2 = Trainer(model2, seed=0)
    ep = trainer2.load_checkpoint(path)
    assert ep == 3
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.allclose(p1, p2)
