import torch
import copy
from model import GPT

device=torch.device("cpu")
policy_model=GPT().to(device)
policy_model.load_state_dict(
    torch.load("gpt_sft.pth", map_location=device, weights_only=True)
)
reference_model = copy.deepcopy(policy_model)
reference_model.eval()
for param in reference_model.parameters():
    param.requires_grad=False
class Critic(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone=copy.deepcopy(model)
        self.value_head=torch.nn.Linear(128,1)


class RewardModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone=copy.deepcopy(model)
        self.reward_head=torch.nn.Linear(128,1)

critic_model=Critic(policy_model).to(device)
reward_model=RewardModel(policy_model).to(device)

