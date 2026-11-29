import torch
import copy
from model import GPT
import torch.nn.functional as F
from preprocess import choosen_ids, rejected_ids,preprocess,collate_fn,train_loader,test_loader,train_data,test_data,tokenizer
device=torch.device("cpu")
from download_dpodataset import dataset

block_size = 128
eos_id = tokenizer.eot_token

def prepare_prompt(prompt):

    prompt = f"### User:\n{prompt}\n\n### Assistant:\n"

    tokens = tokenizer.encode(prompt)

    tokens = tokens[-block_size:]

    input_ids = torch.tensor(
        [tokens],
        dtype=torch.long,
        device=device
    )

    return input_ids
def get_log_probs(model, input_ids):

    logits, _, _ = model(input_ids)
    logits = logits[:, :-1, :]
    targets = input_ids[:, 1:]

    log_probs = F.log_softmax(logits, dim=-1)

    token_log_probs = log_probs.gather(
        dim=-1,
        index=targets.unsqueeze(-1)
    ).squeeze(-1)

    return token_log_probs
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
    def forward(self, input_ids, attention_mask=None):
        __, _, _, hidden_states=self.backbone(input_ids, attention_mask=attention_mask, return_hidden=True)
        value=self.value_head(hidden_states)
        return value.squeeze(-1)

class RewardModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone=copy.deepcopy(model)
        self.reward_head=torch.nn.Linear(128,1)
    def forward(self, input_ids, attention_mask=None):
        __, _, _, hidden_states=self.backbone(input_ids, attention_mask=attention_mask, return_hidden=True)
        if attention_mask is not None:
            last_token_indices=attention_mask.sum(dim=1)-1
            batch_indices=torch.arange(input_ids.size(0), device=input_ids.device)
            last_hidden=hidden_states[batch_indices, last_token_indices, :]
        else:
            last_hidden=hidden_states[:,-1,:]
        reward=self.reward_head(last_hidden)
        return reward.squeeze(-1)
    

    

critic_model=Critic(policy_model).to(device)
reward_model=RewardModel(policy_model).to(device)
def reward_loss(reward_chosen, reward_rejected):
    loss=-F.logsigmoid(reward_chosen-reward_rejected).mean()
    return loss
optimizer=torch.optim.AdamW(
    reward_model.parameters(),
    lr=1e-5
)
for epoch in range(10):
    total_loss=0
    for batch in train_loader:
        chosen_ids=batch["chosen_ids"].to(device)
        rejected_ids=batch["rejected_ids"].to(device)

        optimizer.zero_grad()
        reward_choosen=reward_model(chosen_ids, attention_mask=batch["chosen_attention"].to(device))
        reward_rejected=reward_model(rejected_ids, attention_mask=batch["rejected_attention"].to(device))
        loss=reward_loss(reward_choosen, reward_rejected)
        loss.backward()
        optimizer.step()
        total_loss+=loss.item()
    avg_loss=total_loss/len(train_loader)
reward_model.eval()

correct = 0
total = 0

with torch.no_grad():

    for batch in test_loader:

        chosen_ids = batch["chosen_ids"].to(device)
        rejected_ids = batch["rejected_ids"].to(device)

        chosen_attention = batch["chosen_attention"].to(device)
        rejected_attention = batch["rejected_attention"].to(device)

        reward_chosen = reward_model(
            chosen_ids,
            attention_mask=chosen_attention
        )

        reward_rejected = reward_model(
            rejected_ids,
            attention_mask=rejected_attention
        )

        correct += (reward_chosen > reward_rejected).sum().item()
        total += chosen_ids.size(0)

accuracy = correct / total
reward_model.eval()

for param in reward_model.parameters():
    param.requires_grad = False

torch.save(
    reward_model.state_dict(),
    "reward_model.pth"
)
policy_model.eval()

sample = dataset["train_prefs"][0]

prompt_ids = prepare_prompt(sample["prompt"])

generated_ids = policy_model.generate(
    prompt_ids,
    max_new_tokens=64,
    temperature=0.8,
    eos_token_id=eos_id,
    do_sample=True
)
prompt_length = prompt_ids.size(1)

response_ids = generated_ids[:, prompt_length:]
policy_model.eval()

with torch.no_grad():

    old_log_probs = get_log_probs(
        policy_model,
        generated_ids
    )
