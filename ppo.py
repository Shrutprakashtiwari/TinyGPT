import copy
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from model import GPT
from preprocess import train_loader, test_loader, tokenizer
from download_dpodataset import dataset


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BLOCK_SIZE = 128
MAX_NEW_TOKENS = 48

BATCH_SIZE = 4
PPO_EPOCHS = 4
PPO_UPDATES = 100

RM_EPOCHS = 5

POLICY_LR = 1e-5
CRITIC_LR = 1e-5
REWARD_LR = 1e-5

BETA = 0.1
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPSILON = 0.2
VALUE_COEF = 0.5
ENTROPY_COEF = 0.01
MAX_GRAD_NORM = 1.0

EOS_ID = tokenizer.eot_token

random.seed(42)
torch.manual_seed(42)


def prepare_prompt(prompt):
    prompt = f"### User:\n{prompt}\n\n### Assistant:\n"
    tokens = tokenizer.encode(prompt)
    tokens = tokens[-(BLOCK_SIZE - MAX_NEW_TOKENS):]

    return torch.tensor(
        [tokens],
        dtype=torch.long,
        device=device
    )


policy_model = GPT().to(device)

policy_model.load_state_dict(
    torch.load(
        "gpt_sft.pth",
        map_location=device,
        weights_only=True
    )
)

reference_model = copy.deepcopy(policy_model).to(device)
reference_model.eval()

for param in reference_model.parameters():
    param.requires_grad = False


class Critic(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone = copy.deepcopy(model)
        self.value_head = torch.nn.Linear(128, 1)

    def forward(self, input_ids, attention_mask=None):
        _, _, _, hidden_states = self.backbone(
            input_ids,
            attention_mask=attention_mask,
            return_hidden=True
        )

        values = self.value_head(hidden_states)
        return values.squeeze(-1)


class RewardModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.backbone = copy.deepcopy(model)
        self.reward_head = torch.nn.Linear(128, 1)

    def forward(self, input_ids, attention_mask=None):
        _, _, _, hidden_states = self.backbone(
            input_ids,
            attention_mask=attention_mask,
            return_hidden=True
        )

        if attention_mask is not None:
            last_indices = attention_mask.sum(dim=1) - 1
            batch_indices = torch.arange(
                input_ids.size(0),
                device=input_ids.device
            )

            last_hidden = hidden_states[
                batch_indices,
                last_indices,
                :
            ]
        else:
            last_hidden = hidden_states[:, -1, :]

        return self.reward_head(last_hidden).squeeze(-1)


critic_model = Critic(policy_model).to(device)
reward_model = RewardModel(policy_model).to(device)


def reward_loss(reward_chosen, reward_rejected):
    return -F.logsigmoid(
        reward_chosen - reward_rejected
    ).mean()


def train_reward_model():
    optimizer = torch.optim.AdamW(
        reward_model.parameters(),
        lr=REWARD_LR
    )

    for epoch in range(RM_EPOCHS):
        reward_model.train()
        total_loss = 0
        batches = 0

        for batch in train_loader:
            chosen_ids = batch["chosen_ids"].to(device)
            rejected_ids = batch["rejected_ids"].to(device)

            chosen_attention = batch["chosen_attention"].to(device)
            rejected_attention = batch["rejected_attention"].to(device)

            optimizer.zero_grad()

            reward_chosen = reward_model(
                chosen_ids,
                attention_mask=chosen_attention
            )

            reward_rejected = reward_model(
                rejected_ids,
                attention_mask=rejected_attention
            )

            loss = reward_loss(
                reward_chosen,
                reward_rejected
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                reward_model.parameters(),
                MAX_GRAD_NORM
            )

            optimizer.step()

            total_loss += loss.item()
            batches += 1

        print(
            f"Reward Epoch {epoch + 1}/{RM_EPOCHS} "
            f"Loss: {total_loss / max(batches, 1):.4f}"
        )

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

            correct += (
                reward_chosen > reward_rejected
            ).sum().item()

            total += chosen_ids.size(0)

    accuracy = correct / max(total, 1)

    print(f"Reward Model Accuracy: {accuracy:.4f}")

    torch.save(
        reward_model.state_dict(),
        "reward_model.pth"
    )

    return accuracy


if Path("reward_model.pth").exists():
    reward_model.load_state_dict(
        torch.load(
            "reward_model.pth",
            map_location=device,
            weights_only=True
        )
    )
    print("Loaded existing reward model.")
else:
    train_reward_model()


reward_model.eval()

for param in reward_model.parameters():
    param.requires_grad = False


def get_token_stats(model, input_ids, attention_mask):
    logits, _, _ = model(
        input_ids,
        attention_mask=attention_mask
    )

    logits = logits[:, :-1, :]
    targets = input_ids[:, 1:]

    log_probs = F.log_softmax(logits, dim=-1)

    token_log_probs = log_probs.gather(
        dim=-1,
        index=targets.unsqueeze(-1)
    ).squeeze(-1)

    probabilities = log_probs.exp()
    entropy = -(probabilities * log_probs).sum(dim=-1)

    return token_log_probs, entropy


def collect_rollouts(prompts):
    sequences = []
    prompt_lengths = []
    response_lengths = []
    terminal_flags = []

    policy_model.eval()

    with torch.no_grad():
        for prompt in prompts:
            prompt_ids = prepare_prompt(prompt)

            generated = policy_model.generate(
                prompt_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=1.0,
                top_k=None,
                top_p=None,
                repetition_penalty=1.0,
                eos_token_id=EOS_ID,
                do_sample=True
            )

            response = generated[:, prompt_ids.size(1):]

            if response.size(1) == 0:
                continue

            sequences.append(generated[0])
            prompt_lengths.append(prompt_ids.size(1))
            response_lengths.append(response.size(1))
            terminal_flags.append(
                response[0, -1].item() == EOS_ID
            )

    if not sequences:
        return None

    max_length = max(sequence.size(0) for sequence in sequences)

    batch_size = len(sequences)

    input_ids = torch.full(
        (batch_size, max_length),
        EOS_ID,
        dtype=torch.long,
        device=device
    )

    attention_mask = torch.zeros(
        batch_size,
        max_length,
        dtype=torch.long,
        device=device
    )

    for i, sequence in enumerate(sequences):
        length = sequence.size(0)
        input_ids[i, :length] = sequence
        attention_mask[i, :length] = 1

    action_mask = torch.zeros(
        batch_size,
        max_length - 1,
        device=device
    )

    for i in range(batch_size):
        start = prompt_lengths[i] - 1
        end = start + response_lengths[i]
        action_mask[i, start:end] = 1.0

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "action_mask": action_mask,
        "prompt_lengths": prompt_lengths,
        "response_lengths": response_lengths,
        "terminal_flags": terminal_flags
    }


def calculate_gae(
    rewards,
    values,
    next_values,
    dones,
    action_mask
):
    advantages = torch.zeros_like(rewards)

    gae = torch.zeros(
        rewards.size(0),
        device=device
    )

    for t in reversed(range(rewards.size(1))):
        delta = (
            rewards[:, t]
            + GAMMA * next_values[:, t] * dones[:, t]
            - values[:, t]
        )

        gae = (
            delta
            + GAMMA * GAE_LAMBDA * dones[:, t] * gae
        )

        advantages[:, t] = gae

    advantages = advantages * action_mask
    returns = advantages + values

    return advantages, returns


def prepare_ppo_batch(rollout):
    input_ids = rollout["input_ids"]
    attention_mask = rollout["attention_mask"]
    action_mask = rollout["action_mask"]

    with torch.no_grad():
        old_log_probs, _ = get_token_stats(
            policy_model,
            input_ids,
            attention_mask
        )

        reference_log_probs, _ = get_token_stats(
            reference_model,
            input_ids,
            attention_mask
        )

        all_values = critic_model(
            input_ids,
            attention_mask=attention_mask
        )

        rewards = -BETA * (
            old_log_probs - reference_log_probs
        )

        rm_scores = reward_model(
            input_ids,
            attention_mask=attention_mask
        )

        for i in range(input_ids.size(0)):
            last_action = int(action_mask[i].sum().item())
            start = rollout["prompt_lengths"][i] - 1
            last_position = start + last_action - 1
            rewards[i, last_position] += rm_scores[i]

        values = all_values[:, :-1]
        next_values = all_values[:, 1:]

        dones = action_mask.clone()

        for i, terminal in enumerate(rollout["terminal_flags"]):
            if terminal:
                last_position = (
                    rollout["prompt_lengths"][i]
                    + rollout["response_lengths"][i]
                    - 2
                )
                dones[i, last_position] = 0.0

    advantages, returns = calculate_gae(
        rewards,
        values,
        next_values,
        dones,
        action_mask
    )

    valid_advantages = advantages[action_mask.bool()]

    mean = valid_advantages.mean()
    std = valid_advantages.std(unbiased=False)

    advantages = (
        (advantages - mean) / (std + 1e-8)
    ) * action_mask

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "action_mask": action_mask,
        "old_log_probs": old_log_probs.detach(),
        "advantages": advantages.detach(),
        "returns": returns.detach()
    }


policy_optimizer = torch.optim.AdamW(
    policy_model.parameters(),
    lr=POLICY_LR
)

critic_optimizer = torch.optim.AdamW(
    critic_model.parameters(),
    lr=CRITIC_LR
)


def optimize_ppo(batch):
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    action_mask = batch["action_mask"]

    old_log_probs = batch["old_log_probs"]
    advantages = batch["advantages"]
    returns = batch["returns"]

    batch_size = input_ids.size(0)

    policy_losses = []
    critic_losses = []

    policy_model.eval()

    for epoch in range(PPO_EPOCHS):
        indices = torch.randperm(batch_size)

        for start in range(0, batch_size, BATCH_SIZE):
            selected = indices[start:start + BATCH_SIZE]

            ids = input_ids[selected]
            masks = attention_mask[selected]
            actions = action_mask[selected]

            old_probs = old_log_probs[selected]
            adv = advantages[selected]
            target_returns = returns[selected]

            new_log_probs, entropy = get_token_stats(
                policy_model,
                ids,
                masks
            )

            ratio = torch.exp(new_log_probs - old_probs)

            unclipped = ratio * adv

            clipped = torch.clamp(
                ratio,
                1 - CLIP_EPSILON,
                1 + CLIP_EPSILON
            ) * adv

            policy_loss = -(
                torch.minimum(unclipped, clipped) * actions
            ).sum() / actions.sum().clamp_min(1.0)

            entropy_loss = (
                entropy * actions
            ).sum() / actions.sum().clamp_min(1.0)

            total_policy_loss = (
                policy_loss - ENTROPY_COEF * entropy_loss
            )

            policy_optimizer.zero_grad()
            total_policy_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                policy_model.parameters(),
                MAX_GRAD_NORM
            )

            policy_optimizer.step()

            predicted_values = critic_model(
                ids,
                attention_mask=masks
            )[:, :-1]

            critic_loss = (
                (predicted_values - target_returns).pow(2)
                * actions
            ).sum() / actions.sum().clamp_min(1.0)

            total_critic_loss = VALUE_COEF * critic_loss

            critic_optimizer.zero_grad()
            total_critic_loss.backward()

            torch.nn.utils.clip_grad_norm_(
                critic_model.parameters(),
                MAX_GRAD_NORM
            )

            critic_optimizer.step()

            policy_losses.append(policy_loss.item())
            critic_losses.append(critic_loss.item())

    return (
        sum(policy_losses) / max(len(policy_losses), 1),
        sum(critic_losses) / max(len(critic_losses), 1)
    )


def evaluate_policy(number_of_prompts=10):
    policy_model.eval()
    reward_model.eval()
    reference_model.eval()

    samples = random.sample(
        list(dataset["test_prefs"]),
        min(number_of_prompts, len(dataset["test_prefs"]))
    )

    reward_scores = []
    kl_scores = []

    with torch.no_grad():
        for sample in samples:
            prompt_ids = prepare_prompt(sample["prompt"])

            generated = policy_model.generate(
                prompt_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=1.0,
                top_k=None,
                top_p=None,
                repetition_penalty=1.0,
                eos_token_id=EOS_ID,
                do_sample=True
            )

            attention = torch.ones_like(generated)

            reward = reward_model(
                generated,
                attention_mask=attention
            )

            policy_log_probs, _ = get_token_stats(
                policy_model,
                generated,
                attention
            )

            reference_log_probs, _ = get_token_stats(
                reference_model,
                generated,
                attention
            )

            start = prompt_ids.size(1) - 1

            response_log_probs = policy_log_probs[:, start:]
            reference_response_log_probs = reference_log_probs[:, start:]

            kl = (
                response_log_probs - reference_response_log_probs
            ).mean()

            reward_scores.append(reward.item())
            kl_scores.append(kl.item())

    mean_reward = sum(reward_scores) / max(len(reward_scores), 1)
    mean_kl = sum(kl_scores) / max(len(kl_scores), 1)

    print(
        f"Evaluation | Reward: {mean_reward:.4f} | "
        f"Approx KL: {mean_kl:.4f}"
    )

    return mean_reward, mean_kl


train_prompts = [
    sample["prompt"]
    for sample in dataset["train_prefs"]
]

for update in range(1, PPO_UPDATES + 1):
    prompts = random.sample(
        train_prompts,
        min(BATCH_SIZE, len(train_prompts))
    )

    rollout = collect_rollouts(prompts)

    if rollout is None:
        print("No valid responses generated. Skipping update.")
        continue

    ppo_batch = prepare_ppo_batch(rollout)

    policy_loss, critic_loss = optimize_ppo(ppo_batch)

    print(
        f"Update {update}/{PPO_UPDATES} | "
        f"Policy Loss: {policy_loss:.4f} | "
        f"Critic Loss: {critic_loss:.4f}"
    )

    if update % 10 == 0:
        evaluate_policy()

        torch.save(
            policy_model.state_dict(),
            "ppo_policy.pth"
        )

        torch.save(
            critic_model.state_dict(),
            "ppo_critic.pth"
        )

torch.save(
    policy_model.state_dict(),
    "ppo_policy.pth"
)

torch.save(
    critic_model.state_dict(),
    "ppo_critic.pth"
)

torch.save(
    reward_model.state_dict(),
    "reward_model.pth"
)

print("PPO training completed.")
