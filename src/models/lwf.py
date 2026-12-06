import copy

import torch
import torch.nn.functional as F


def make_teacher(model):
    """Frozen copy of the model, used as the teacher while training on the next batch."""
    teacher = copy.deepcopy(model).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def distillation_loss(student_logits, teacher_logits, old_labels, temperature: float = 2.0):
    """Keep the student's predictions close to the teacher's, only for genera seen in earlier batches."""
    if old_labels is None or not old_labels.any():
        return student_logits.new_zeros(())
    soft = torch.sigmoid(teacher_logits[:, old_labels] / temperature)
    return F.binary_cross_entropy_with_logits(
        student_logits[:, old_labels] / temperature, soft
    ) * (temperature ** 2)