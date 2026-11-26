"""
grpo_trainer.py

GRPO trainer for CodeAlchemist.

Pipeline:

SFT LoRA checkpoint
        ↓
Generate group of solutions
        ↓
Reward each solution
        ↓
Group-relative advantages
        ↓
Clipped GRPO objective
        ↓
KL regularization
        ↓
LoRA update

Memory-optimized version.

Important:
    - Candidates are generated ONE AT A TIME.
    - Generated candidates are kept on CPU.
    - Log probabilities are calculated ONE CANDIDATE AT A TIME.
    - Gradients accumulate across the group.
    - One optimizer step is performed per problem.

Diagnostic mode:
    - GROUP_SIZE = 4
    - GRPO_MAX_PROBLEMS = 5
    - MAX_INPUT_LENGTH = 1024
    - GENERATION_MAX_LENGTH = 768

Training dataset:
    3388 samples

Held-out test dataset:
    377 samples

No test samples are used during GRPO.
"""

from __future__ import annotations

import sys
import json
from pathlib import Path
import os
import shutil
import tempfile


# ======================================================
# PROJECT ROOT PATH
# ======================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ======================================================
# THIRD-PARTY IMPORTS
# ======================================================

import torch
import torch.nn.functional as F

from grpo.probabilities import sequence_probability
from grpo.dynamic_clipping import DynamicClipper
from grpo.grpo_loss import compute_dc_grpo_loss
from grpo.advantages import compute_group_advantages

from torch.optim import AdamW
from tqdm import tqdm

from peft import PeftModel

# ======================================================
# PROJECT IMPORTS
# ======================================================

from models.base.model_factory import ModelFactory
from data_pipeline.prompt_builder import PromptBuilder
from rewards.reward_pipeline import RewardPipeline

from configs.paths import TRAIN_DATASET
from configs.train_config import TRAIN_CONFIG


class GRPOTrainer:

    # ======================================================
    # INITIALIZATION
    # ======================================================

    def __init__(self):

        print("=" * 70)
        print("INITIALIZING GRPO TRAINER")
        print("=" * 70)

        # ==================================================
        # DEVICE
        # ==================================================

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print(f"Using device: {self.device}")

        if self.device.type == "cuda":

            print(
                f"GPU: "
                f"{torch.cuda.get_device_name(0)}"
            )

            print(
                f"GPU Memory: "
                f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
            )

        # ==================================================
        # OUTPUT DIRECTORY + RESUME CHECK
        # Must be initialized before loading the policy adapter.
        # ==================================================

        self.save_dir = Path("checkpoints/grpo")
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer_steps = 0
        self.start_index = 0
        self.training_results = []
        self.resume_checkpoint_path = None

        resume_enabled = getattr(TRAIN_CONFIG, "GRPO_RESUME", True)
        progress_path = self.save_dir / "progress.json"

        if resume_enabled and progress_path.is_file():
            with open(progress_path, "r", encoding="utf-8") as f:
                progress = json.load(f)

            checkpoint_name = progress.get("latest_checkpoint")
            if (
                not isinstance(checkpoint_name, str)
                or not checkpoint_name
                or Path(checkpoint_name).name != checkpoint_name
            ):
                raise RuntimeError(
                    "Invalid latest_checkpoint value in checkpoints/grpo/progress.json."
                )

            candidate_path = self.save_dir / checkpoint_name
            required_files = (
                candidate_path / "adapter_config.json",
                candidate_path / "trainer_state.pt",
            )
            has_adapter_weights = (
                (candidate_path / "adapter_model.safetensors").is_file()
                or (candidate_path / "adapter_model.bin").is_file()
            )

            if (
                not candidate_path.is_dir()
                or not all(path.is_file() for path in required_files)
                or not has_adapter_weights
            ):
                raise RuntimeError(
                    f"Progress file points to an incomplete checkpoint: {candidate_path}"
                )

            self.resume_checkpoint_path = candidate_path
            print(f"Resume enabled. Policy adapter: {candidate_path}")

        elif not resume_enabled:
            print("GRPO resume disabled; policy will start from the SFT adapter.")
        else:
            print("No periodic GRPO checkpoint found; policy will start from SFT.")

        # ==================================================
        # LOAD BASE MODEL
        # ==================================================

        print("\nLoading base model...")

        base_model, tokenizer = ModelFactory.load()

        self.tokenizer = tokenizer

        # ==================================================
        # LOAD SFT LoRA CHECKPOINT
        # ==================================================

        # Explicitly use the selected SFT checkpoint.
        self.sft_path = Path(
            "checkpoints/sft/epoch_2"
        )

        if not self.sft_path.exists():

            raise FileNotFoundError(
                f"SFT checkpoint not found: {self.sft_path}"
            )

        policy_path = (
            self.resume_checkpoint_path
            if self.resume_checkpoint_path is not None
            else self.sft_path
        )

        print(f"Loading trainable policy adapter: {policy_path}")

        # --------------------------------------------------
        # DEFAULT ADAPTER
        #
        # On a fresh run this starts from SFT.
        # On resume this loads the most recent GRPO adapter.
        # --------------------------------------------------

        self.model = PeftModel.from_pretrained(
            base_model,
            policy_path,
            adapter_name="default",
            is_trainable=True
        )

        # --------------------------------------------------
        # REFERENCE ADAPTER
        #
        # This is a frozen copy of the SFT LoRA adapter.
        # --------------------------------------------------

        self.model.load_adapter(

            self.sft_path,

            adapter_name="reference",

            is_trainable=False

        )

        # --------------------------------------------------
        # Use the trainable adapter as the active policy.
        # --------------------------------------------------

        self.model.set_adapter(
            "default"
        )

        print(
            "\nLoaded SFT LoRA adapters:"
        )

        print(
            "  default   : trainable GRPO policy"
        )

        print(
            "  reference : frozen SFT reference policy"
        )

        # ==================================================
        # MODEL CONFIGURATION
        # ==================================================

        if hasattr(
            self.model,
            "config"
        ):

            self.model.config.use_cache = False

        if hasattr(
            self.model,
            "gradient_checkpointing_enable"
        ):

            self.model.gradient_checkpointing_enable()

            print(
                "Gradient checkpointing: ENABLED"
            )

        if hasattr(
            self.model,
            "enable_input_require_grads"
        ):

            self.model.enable_input_require_grads()

        # ==================================================
        # MOVE MODEL
        # ==================================================

        self.model.to(
            self.device
        )

        self.model.print_trainable_parameters()

        # ==================================================
        # ADAPTER SANITY CHECK
        # ==================================================

        print(
            "\nAdapter configuration:"
        )

        print(
            f"Active adapter: "
            f"{self.model.active_adapter}"
        )

        # ==================================================
        # REWARD PIPELINE
        # ==================================================

        print(
            "\nInitializing reward pipeline..."
        )

        self.reward_pipeline = RewardPipeline()

        # ==================================================
        # PROMPT BUILDER
        # ==================================================

        self.prompt_builder = PromptBuilder()

        # ==================================================
        # LOAD TRAINING DATA
        # ==================================================

        print(
            "\nLoading GRPO training dataset:"
        )

        print(
            TRAIN_DATASET
        )

        with open(
            TRAIN_DATASET,
            "r",
            encoding="utf-8"
        ) as f:

            self.dataset = json.load(f)

        print(
            f"Training samples available: "
            f"{len(self.dataset)}"
        )

        # ==================================================
        # OPTIMIZER
        # ==================================================

        trainable_parameters = [

            p

            for p in self.model.parameters()

            if p.requires_grad

        ]

        trainable_count = sum(
            p.numel()
            for p in trainable_parameters
        )

        print(
            f"Trainable parameters: "
            f"{trainable_count:,}"
        )

        grpo_lr = getattr(
            TRAIN_CONFIG,
            "GRPO_LEARNING_RATE",
            TRAIN_CONFIG.LEARNING_RATE
        )

        grpo_weight_decay = getattr(
            TRAIN_CONFIG,
            "GRPO_WEIGHT_DECAY",
            TRAIN_CONFIG.WEIGHT_DECAY
        )

        self.optimizer = AdamW(

            trainable_parameters,

            lr=grpo_lr,

            weight_decay=grpo_weight_decay

        )

        # ==================================================
        # OPTIMIZER / RESUME LOGGING
        # ==================================================

        print(
            f"GRPO learning rate: {grpo_lr}"
        )

        print(
            f"GRPO weight decay: "
            f"{grpo_weight_decay}"
        )

        # ==================================================
        # MIXED PRECISION
        # ==================================================

        self.use_amp = (

            self.device.type == "cuda"

            and getattr(
                TRAIN_CONFIG,
                "USE_FP16",
                True
            )

        )

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.use_amp
        )

        print(
            f"FP16: "
            f"{'ENABLED' if self.use_amp else 'DISABLED'}"
        )

        # Restore optimizer/scaler/progress after those objects exist.
        if self.resume_checkpoint_path is not None:
            self.load_training_state()


        
        # ==================================================
        # GRPO CONFIGURATION
        # ==================================================

        self.group_size = getattr(
            TRAIN_CONFIG,
            "GROUP_SIZE",
            5
        )

        self.max_input_length = getattr(
            TRAIN_CONFIG,
            "MAX_INPUT_LENGTH",
            768
        )

        self.generation_max_length = getattr(
            TRAIN_CONFIG,
            "GENERATION_MAX_LENGTH",
            512
        )

        self.generation_temperature = getattr(
            TRAIN_CONFIG,
            "GENERATION_TEMPERATURE",
            getattr(
                TRAIN_CONFIG,
                "TEMPERATURE",
                0.8
            )
        )

        self.generation_top_p = getattr(
            TRAIN_CONFIG,
            "GENERATION_TOP_P",
            getattr(
                TRAIN_CONFIG,
                "TOP_P",
                0.95
            )
        )

        self.generation_top_k = getattr(
            TRAIN_CONFIG,
            "GENERATION_TOP_K",
            getattr(
                TRAIN_CONFIG,
                "TOP_K",
                50
            )
        )

        self.clip_epsilon = getattr(
            TRAIN_CONFIG,
            "CLIP_EPSILON",
            0.20
        )

        self.kl_coefficient = getattr(
            TRAIN_CONFIG,
            "KL_COEFFICIENT",
            0.01
        )


        self.dc_clipper = DynamicClipper(
            epsilon=self.clip_epsilon,
            gamma=getattr(TRAIN_CONFIG, "GAMMA", 1.8),
            lambda_=getattr(TRAIN_CONFIG, "LAMBDA", 0.15),
        )


        self.max_grad_norm = getattr(
            TRAIN_CONFIG,
            "GRPO_MAX_GRAD_NORM",
            getattr(
                TRAIN_CONFIG,
                "MAX_GRAD_NORM",
                1.0
            )
        )

        self.grpo_max_problems = getattr(
            TRAIN_CONFIG,
            "GRPO_MAX_PROBLEMS",
            None
        )

        

        print(f"GRPO problem limit: {self.grpo_max_problems}")
        


        print("\nGRPO configuration:")

        print(
            f"Group size: "
            f"{self.group_size}"
        )

        print(
            f"Max input length: "
            f"{self.max_input_length}"
        )

        print(
            f"Max new tokens: "
            f"{self.generation_max_length}"
        )

        print(
            f"Temperature: "
            f"{self.generation_temperature}"
        )

        print(
            f"Top-p: "
            f"{self.generation_top_p}"
        )

        print(
            f"Top-k: "
            f"{self.generation_top_k}"
        )

        print(
            f"Clip epsilon: "
            f"{self.clip_epsilon}"
        )

        print(
            f"KL coefficient: "
            f"{self.kl_coefficient}"
        )

        print(
            f"Max gradient norm: "
            f"{self.max_grad_norm}"
        )

        print(
            f"Diagnostic problems: "
            f"{self.grpo_max_problems}"
        )

        print("=" * 70)

    # ======================================================
    # MEMORY CLEANUP
    # ======================================================

    def clear_memory(self):

        if self.device.type == "cuda":

            torch.cuda.empty_cache()

    # ======================================================
    # BUILD PROMPT
    # ======================================================

    def build_prompt(
        self,
        sample: dict
    ) -> str:

        return self.prompt_builder.build_prompt(
            sample
        )

    # ======================================================
    # GENERATE GROUP
    # ======================================================

    @torch.no_grad()
    def generate_group(
        self,
        prompt: str
    ):

        print(
            "\n" + "=" * 70
        )

        print(
            "GENERATING CANDIDATE GROUP"
        )

        print(
            "=" * 70
        )

        # --------------------------------------------------
        # Make sure generation uses GRPO policy adapter.
        # --------------------------------------------------

        self.model.set_adapter(
            "default"
        )

        # --------------------------------------------------
        # Tokenize prompt
        # --------------------------------------------------

        encoded = self.tokenizer(

            prompt,

            return_tensors="pt",

            truncation=True,

            max_length=self.max_input_length,

            padding=False

        )

        input_ids = encoded[
            "input_ids"
        ].to(
            self.device
        )

        attention_mask = encoded[
            "attention_mask"
        ].to(
            self.device
        )

        prompt_length = input_ids.shape[1]

        print(
            f"Prompt length: "
            f"{prompt_length} tokens"
        )

        print(
            f"Generating "
            f"{self.group_size} candidates..."
        )

        # --------------------------------------------------
        # Evaluation mode for generation
        # --------------------------------------------------

        self.model.eval()

        candidates = []

        # --------------------------------------------------
        # Generate one candidate at a time
        # --------------------------------------------------

        for candidate_idx in range(
            self.group_size
        ):

            print(
                f"\nGenerating candidate "
                f"{candidate_idx + 1}/"
                f"{self.group_size}"
            )

            generated = self.model.generate(

                input_ids=input_ids,

                attention_mask=attention_mask,

                max_new_tokens=(
                    self.generation_max_length
                ),

                do_sample=True,

                temperature=(
                    self.generation_temperature
                ),

                top_p=(
                    self.generation_top_p
                ),

                top_k=(
                    self.generation_top_k
                ),

                num_return_sequences=1,

                pad_token_id=(
                    self.tokenizer.pad_token_id
                ),

                eos_token_id=(
                    self.tokenizer.eos_token_id
                ),

                use_cache=True

            )

            # --------------------------------------------------
            # Move sequence to CPU immediately
            # --------------------------------------------------

            generated_cpu = (
                generated.detach().cpu()
            )

            candidates.append(
                generated_cpu
            )

            total_tokens = (
                generated_cpu.shape[1]
            )

            generated_tokens = max(
                total_tokens - prompt_length,
                0
            )

            print(
                f"Total sequence length: "
                f"{total_tokens} tokens"
            )

            print(
                f"Generated tokens: "
                f"{generated_tokens}"
            )

            del generated

            self.clear_memory()

        # --------------------------------------------------
        # Free prompt tensors
        # --------------------------------------------------

        del input_ids
        del attention_mask

        self.clear_memory()

        print(
            "\nGenerated "
            f"{len(candidates)} candidate solutions."
        )

        return (
            candidates,
            prompt_length
        )

    # ======================================================
    # DECODE GENERATED CANDIDATES
    # ======================================================

    def decode_completions(self, candidates, prompt_length):
        completions = []

        print("\nDecoding candidates...")

        for idx, sequence in enumerate(candidates):
            completion_tokens = sequence[0, prompt_length:]

            raw_text = self.tokenizer.decode(
                completion_tokens,
                skip_special_tokens=True
            )

            raw_text = raw_text.strip()

            print(f"\n{'=' * 60}")
            print(f"RAW CANDIDATE {idx + 1}")
            print(f"{'=' * 60}")
            print(repr(raw_text[:1000]))

            completions.append(raw_text)

            print(
                f"Candidate {idx + 1}: "
                f"{len(raw_text)} characters, "
                f"{len(raw_text.splitlines())} lines"
            )

        return completions

    # ======================================================
    # SAVE GENERATED CANDIDATES
    # ======================================================

    def save_debug_candidates(
        self,
        problem_index,
        prompt,
        codes,
        rewards,
        reward_details
    ):

        debug_dir = (

            self.save_dir
            / "debug"
            / f"problem_{problem_index:04d}"

        )

        debug_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # --------------------------------------------------
        # Save prompt
        # --------------------------------------------------

        prompt_path = (
            debug_dir
            / "prompt.txt"
        )

        prompt_path.write_text(
            prompt,
            encoding="utf-8"
        )

        # --------------------------------------------------
        # Save candidates
        # --------------------------------------------------

        candidate_info = []

        for idx, code in enumerate(
            codes
        ):

            candidate_number = idx + 1

            code_path = (

                debug_dir
                / f"candidate_{candidate_number}.py"

            )

            code_path.write_text(
                code,
                encoding="utf-8"
            )

            details = reward_details[idx]

            candidate_info.append({

                "candidate":
                    candidate_number,

                "reward":
                    rewards[idx],

                "compilation":
                    details.get(
                        "compilation",
                        0.0
                    ),

                "correctness":
                    details.get(
                        "correctness",
                        0.0
                    ),

                "efficiency":
                    details.get(
                        "efficiency",
                        0.0
                    ),

                "characters":
                    len(code),

                "lines":
                    len(
                        code.splitlines()
                    )

            })

        # --------------------------------------------------
        # Save metadata
        # --------------------------------------------------

        metadata_path = (
            debug_dir
            / "metadata.json"
        )

        with open(
            metadata_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                {
                    "problem_index":
                        problem_index,

                    "candidates":
                        candidate_info
                },
                f,
                indent=2
            )

        print(
            "\nDebug candidates saved to:"
        )

        print(
            debug_dir
        )

    # ======================================================
    # COMPUTE REWARDS
    # ======================================================

    def compute_rewards(
        self,
        codes,
        sample
    ):
        """
        Calculate rewards for the complete GRPO candidate group.

        The efficiency reward is group-relative, so ALL generated
        candidates must be passed to the reward pipeline together.
        """

        input_output = sample.get(
            "input_output",
            {}
        )

        print(
            "\nRewards:"
        )

        # --------------------------------------------------
        # Compute rewards for the ENTIRE candidate group
        # --------------------------------------------------

        reward_details = self.reward_pipeline.compute_group(
            candidates=codes,
            input_output=input_output
        )

        # --------------------------------------------------
        # Extract total rewards
        # --------------------------------------------------

        rewards = [
            details["reward"]
            for details in reward_details
        ]

        # --------------------------------------------------
        # Display reward information
        # --------------------------------------------------

        for idx, details in enumerate(
            reward_details
        ):

            print(
                f"Candidate {idx + 1}: "
                f"reward={details['reward']:.4f} | "
                f"compile={details['compilation']:.4f} | "
                f"correct={details['correctness']:.4f} | "
                f"efficiency={details['efficiency']:.4f}"
            )

        return (
            rewards,
            reward_details
        )

    # ======================================================
    # GROUP ADVANTAGES
    # ======================================================

    def compute_advantages(self, rewards):
        rewards_tensor = torch.tensor(
            rewards,
            dtype=torch.float32,
            device=self.device
        )

        advantages = compute_group_advantages(
            rewards_tensor
        )

        return advantages

    # ======================================================
    # COMPLETION LOG PROBABILITIES
    # ======================================================

    def compute_completion_log_probs(
        self,
        sequence,
        prompt_length
    ):
        """
        Calculate the summed log probability of generated completion tokens.

        Args:
            sequence:
                Complete token sequence containing prompt + completion.
                Shape: [1, sequence_length]

            prompt_length:
                Number of tokens belonging to the prompt.

        Returns:
            Scalar tensor containing the sum of completion-token
            log probabilities.

        No length normalization is applied.
        """

        self.model.set_adapter("default")

        sequence = sequence.to(self.device)

        if sequence.ndim != 2 or sequence.shape[0] != 1:
            raise ValueError(
                "Expected sequence shape [1, sequence_length]."
            )

        sequence_length = sequence.shape[1]

        if not 0 < prompt_length < sequence_length:
            raise ValueError(
                f"Invalid prompt_length={prompt_length} "
                f"for sequence length {sequence_length}."
            )

        # Each candidate should be an unpadded sequence.
        # Do not infer padding from token IDs here because EOS and PAD
        # may share the same token ID.

        attention_mask = torch.ones_like(
            sequence,
            dtype=torch.long
        )

        outputs = self.model(
            input_ids=sequence,
            attention_mask=attention_mask,
            use_cache=False
        )

        logits = outputs.logits

    # Position t predicts token t+1.

        shift_logits = logits[:, :-1, :].float()
        shift_tokens = sequence[:, 1:]

        token_log_probs = torch.log_softmax(
            shift_logits,
            dim=-1
        ).gather(
            dim=-1,
            index=shift_tokens.unsqueeze(-1)
        ).squeeze(-1)

    # The shifted position prompt_length - 1 predicts the first
    # completion token.

        completion_start = prompt_length - 1

        completion_token_log_probs = token_log_probs[
            :,
            completion_start:
        ]

    # Sum completion-token log probabilities.

        sequence_log_probability = (
            completion_token_log_probs.sum(dim=1)
        )

        return sequence_log_probability

    # ======================================================
    # COMPLETION TOKEN LOG PROBABILITIES
    # ======================================================

    def compute_completion_token_log_probs(
        self,
        sequence,
        prompt_length
    ):
        """
        Calculate token-level log probabilities for generated completion tokens.

        Args:
            sequence:
                Complete token sequence containing prompt + completion.
                Shape: [1, sequence_length]

            prompt_length:
                Number of prompt tokens.

        Returns:
            token_log_probs:
                Tensor of shape [1, sequence_length - 1].

            completion_mask:
                Boolean tensor identifying completion-token positions,
                with the same shape as token_log_probs.

        Prompt-token positions are excluded by completion_mask.
        """

        self.model.set_adapter("default")

        sequence = sequence.to(self.device)

        if sequence.ndim != 2 or sequence.shape[0] != 1:
            raise ValueError(
                "Expected sequence shape [1, sequence_length]."
            )

        sequence_length = sequence.shape[1]

        if not 0 < prompt_length < sequence_length:
            raise ValueError(
                f"Invalid prompt_length={prompt_length} "
                f"for sequence length {sequence_length}."
            )

    # Candidates must be unpadded.
    # This preserves EOS even if EOS and PAD share an ID.

        attention_mask = torch.ones_like(
            sequence,
            dtype=torch.long
        )

        outputs = self.model(
            input_ids=sequence,
            attention_mask=attention_mask,
            use_cache=False
        )

        logits = outputs.logits

    # Shift so position t predicts token t+1.

        shift_logits = logits[:, :-1, :].float()
        shift_tokens = sequence[:, 1:]

        token_log_probs = torch.log_softmax(
            shift_logits,
            dim=-1
        ).gather(
            dim=-1,
            index=shift_tokens.unsqueeze(-1)
        ).squeeze(-1)

    # Identify positions corresponding to generated tokens.

        completion_start = prompt_length - 1

        completion_mask = torch.zeros_like(
            token_log_probs,
            dtype=torch.bool
        )

        completion_mask[
            :,
            completion_start:
        ] = True

        return token_log_probs, completion_mask

    # ======================================================
    # REFERENCE TOKEN LOG PROBABILITIES
    # ======================================================

    @torch.no_grad()
    def compute_reference_token_log_probs(
        self,
        sequence,
        prompt_length
    ):
        """
        Calculate completion-token log probabilities
        using the frozen SFT reference adapter.

        Assumes sequence contains an unpadded prompt
        followed by its generated completion.
        """

        previous_adapter = "default"

        try:
            # Switch to the frozen SFT reference adapter
            self.model.set_adapter("reference")

            sequence = sequence.to(self.device)

            if sequence.ndim != 2 or sequence.shape[0] != 1:
                raise ValueError(
                    "Expected sequence shape [1, sequence_length]."
                )

            sequence_length = sequence.shape[1]

            if not 0 < prompt_length < sequence_length:
                raise ValueError(
                    f"Invalid prompt_length={prompt_length} "
                    f"for sequence_length={sequence_length}."
                )

        # Safe only because this candidate is unpadded
            attention_mask = torch.ones_like(sequence)

            outputs = self.model(
                input_ids=sequence,
                attention_mask=attention_mask,
                use_cache=False
            )

            logits = outputs.logits

        # Shift logits and tokens for next-token prediction
            shift_logits = logits[:, :-1, :].float()
            shift_tokens = sequence[:, 1:]

            log_probs = F.log_softmax(
                shift_logits,
                dim=-1
            )

            token_log_probs = log_probs.gather(
                dim=-1,
                index=shift_tokens.unsqueeze(-1)
            ).squeeze(-1)

        # Include completion tokens, excluding prompt tokens
            completion_mask = torch.zeros_like(
                token_log_probs,
                dtype=torch.bool
            )

            completion_start = prompt_length - 1

            completion_mask[:, completion_start:] = True

            return token_log_probs, completion_mask

        finally:
            # Restore the GRPO policy adapter even if an error occurs
            
            self.model.set_adapter(previous_adapter)
    # ======================================================
    # TRAIN ONE SAMPLE
    # ======================================================

    def train_on_sample(
        self,
        sample,
        problem_index
    ):

        print(
            "\n" + "=" * 70
        )

        print(
            f"PROCESSING PROBLEM "
            f"{problem_index}"
        )

        print(
            "=" * 70
        )

        # ==================================================
        # BUILD PROMPT
        # ==================================================

        prompt = self.build_prompt(
            sample
        )

        # ==================================================
        # GENERATE
        # ==================================================

        candidates, prompt_length = (
            self.generate_group(
                prompt
            )
        )

        # ==================================================
        # DECODE
        # ==================================================

        codes = self.decode_completions(

            candidates,

            prompt_length

        )

        print(
            f"\nGenerated "
            f"{len(codes)} candidate solutions."
        )

        # ==================================================
        # REWARDS
        # ==================================================

        rewards, reward_details = (
            self.compute_rewards(

                codes,

                sample

            )
        )

        # ==================================================
        # SAVE DEBUG CANDIDATES
        # ==================================================

        self.save_debug_candidates(

            problem_index=problem_index,

            prompt=prompt,

            codes=codes,

            rewards=rewards,

            reward_details=reward_details

        )

        # ==================================================
        # ADVANTAGES
        # ==================================================

        advantages = (
            self.compute_advantages(
                rewards
            )
        )

        if torch.allclose(
            advantages,
            torch.zeros_like(advantages)
        ):

            print(
                "\nNo relative reward signal."
            )

            print(
                "Skipping GRPO update for this problem."
            )

            del candidates
            del advantages

            self.clear_memory()

            return {
                "problem_index": problem_index,
                "mean_reward": (
                    sum(rewards) / len(rewards)
                ),
                "policy_loss": 0.0,
                "kl": 0.0,
                "loss": 0.0,
                "reward_details": reward_details,
                "update_skipped": True,
                "reason": "identical_rewards"
            }

        print(
            "\nAdvantages:"
        )

        print(
            advantages.detach()
            .cpu()
            .tolist()
        )

        group_size = len(
            candidates
        )

        # ==================================================
        # OLD LOG PROBS
        # ==================================================

        old_log_probs = []

        # ==================================================
        # REFERENCE LOG PROBS
        # ==================================================

        reference_token_log_probs = []

        reference_token_masks = []

        print(
            "\nCalculating old/reference "
            "log probabilities..."
        )

        # Make sure policy adapter is active before
        # calculating old log probabilities.
        self.model.set_adapter(
            "default"
        )

        self.model.eval()

        with torch.no_grad():

            for candidate_idx in range(
                group_size
            ):

                print(
                    f"Log probabilities "
                    f"{candidate_idx + 1}/"
                    f"{group_size}"
                )

                sequence = candidates[
                    candidate_idx
                ].to(
                    self.device
                )

                # --------------------------------------------------
                # Old policy
                # --------------------------------------------------

                old_lp = (
                    self.compute_completion_log_probs(

                        sequence,

                        prompt_length

                    )
                )

                # --------------------------------------------------
                # Reference policy
                # --------------------------------------------------

                ref_token_lp, ref_mask = (
                    self.compute_reference_token_log_probs(

                        sequence,

                        prompt_length

                    )
                )

                old_log_probs.append(
                    old_lp.detach()
                )

                reference_token_log_probs.append(
                    ref_token_lp.detach()
                )

                reference_token_masks.append(
                    ref_mask.detach()
                )

                del sequence
                del old_lp
                del ref_token_lp
                del ref_mask

                self.clear_memory()

        # ==================================================
        # TRAINING MODE
        # ==================================================

        # Make absolutely sure we train the GRPO adapter.
        self.model.set_adapter(
            "default"
        )

        self.model.train()

        # ==================================================
        # ZERO GRADIENT
        # ==================================================

        self.optimizer.zero_grad(
            set_to_none=True
        )

        total_policy_loss = 0.0
        total_kl = 0.0
        total_loss = 0.0

        successful_backward = 0

        # ==================================================
        # PROCESS ONE CANDIDATE AT A TIME
        # ==================================================

        print(
            "\nPerforming GRPO updates..."
        )

        for candidate_idx in range(
            group_size
        ):

            print(
                "\n" + "-" * 60
            )

            print(
                f"GRPO candidate "
                f"{candidate_idx + 1}/"
                f"{group_size}"
            )

            print(
                "-" * 60
            )

            # Always use GRPO policy adapter.
            self.model.set_adapter(
                "default"
            )

            sequence = candidates[
                candidate_idx
            ].to(
                self.device
            )

            advantage = advantages[
                candidate_idx:
                candidate_idx + 1
            ]

            old_lp = old_log_probs[
                candidate_idx
            ]

            ref_token_lp = (
                reference_token_log_probs[
                    candidate_idx
                ]
            )

            ref_mask = (
                reference_token_masks[
                    candidate_idx
                ]
            )

            # ==================================================
            # FORWARD
            # ==================================================

            with torch.autocast(

                device_type="cuda",

                dtype=torch.float16,

                enabled=self.use_amp

            ):

                # --------------------------------------------------
                # Current completion log probability
                # --------------------------------------------------

                current_lp = (
                    self.compute_completion_log_probs(

                        sequence,

                        prompt_length

                    )
                )

                # --------------------------------------------------
                # PPO / GRPO ratio
                # --------------------------------------------------

                log_ratio = (
                    current_lp - old_lp
                )

                log_ratio = torch.clamp(
                    log_ratio,
                    min=-20.0,
                    max=20.0
                )

                ratio = torch.exp(
                    log_ratio
                )

# ==================================================
# DC-GRPO DYNAMIC CLIPPING
# ==================================================

# Convert old sequence log probability into
# sequence-level generation probability p_i.
#
# The paper uses:
# p_i = exp(sum_t log pi_old(token_t))
#
# No length normalization is applied.

                generation_probability = (
                    sequence_probability(
                    old_lp
                    )
                )

# Calculate response-specific clipping bounds.

                lower_bound, upper_bound = (
                    self.dc_clipper.compute(
                        generation_probability,
                        advantage,
                    )
                )

                dc_details = self.dc_clipper.compute_details(
                    generation_probability,
                    advantage,
                )

                print(
                    f"Generation probability: "
                    f"{generation_probability.item():.6e}"
                )

                print(
                    f"DC clipping weight (delta): "
                    f"{dc_details['delta'].item():.6f}"
                )

                print(
                    f"Dynamic lower bound: "
                    f"{lower_bound.item():.6f}"
                )

                print(
                    f"Dynamic upper bound: "
                    f"{upper_bound.item():.6f}"
                )

# DC-GRPO clipped objective.

                policy_loss = compute_dc_grpo_loss(
                    ratio=ratio,
                    advantages=advantage,
                    lower_bound=lower_bound,
                    upper_bound=upper_bound,
                )

                # ==================================================
                # TOKEN-LEVEL KL
                # ==================================================

                current_token_lp, current_mask = (
                    self.compute_completion_token_log_probs(

                        sequence,

                        prompt_length

                    )
                )

                # --------------------------------------------------
                # Only compare generated completion tokens
                # --------------------------------------------------

                kl_mask = (
                    current_mask
                    & ref_mask
                )

                # --------------------------------------------------
                # Sampled-token KL estimator:
                #
                # log pi(token) - log pi_ref(token)
                #
                # Averaged over generated tokens.
                # --------------------------------------------------

                token_kl = (
                    current_token_lp
                    - ref_token_lp
                )

                masked_token_kl = (
                    token_kl
                    * kl_mask.float()
                )

                valid_tokens = (
                    kl_mask.float().sum()
                )

                kl = (
                    masked_token_kl.sum()
                    / torch.clamp(
                        valid_tokens,
                        min=1.0
                    )
                )

                # --------------------------------------------------
                # Final GRPO loss
                # --------------------------------------------------

                candidate_loss = (

                    policy_loss

                    + self.kl_coefficient * kl

                )

                scaled_loss = (
                    candidate_loss / group_size
                )

            # ==================================================
            # CHECK LOSS
            # ==================================================

            if not torch.isfinite(
                scaled_loss
            ):

                print(
                    f"WARNING: Non-finite loss "
                    f"for candidate "
                    f"{candidate_idx + 1}"
                )

                del sequence
                del advantage
                del old_lp
                del ref_token_lp
                del ref_mask
                del current_lp
                del current_token_lp
                del current_mask
                del kl_mask
                del token_kl
                del masked_token_kl
                del valid_tokens
                del policy_loss
                del kl
                del candidate_loss
                del scaled_loss

                self.clear_memory()

                continue

            # ==================================================
            # BACKWARD
            # ==================================================

            self.scaler.scale(
                scaled_loss
            ).backward()

            successful_backward += 1

            # ==================================================
            # LOGGING
            # ==================================================

            candidate_policy_loss = (
                policy_loss.detach().item()
            )

            candidate_kl = (
                kl.detach().item()
            )

            candidate_total_loss = (
                candidate_loss.detach().item()
            )

            total_policy_loss += (
                candidate_policy_loss
            )

            total_kl += (
                candidate_kl
            )

            total_loss += (
                candidate_total_loss
            )

            print(
                f"Reward: "
                f"{rewards[candidate_idx]:.4f}"
            )

            print(
                f"Advantage: "
                f"{advantage.item():.4f}"
            )

            print(
                f"Policy loss: "
                f"{candidate_policy_loss:.6f}"
            )

            print(
                f"KL: "
                f"{candidate_kl:.6f}"
            )

            print(
                f"Candidate loss: "
                f"{candidate_total_loss:.6f}"
            )

            # ==================================================
            # CLEANUP
            # ==================================================

            del sequence
            del advantage
            del old_lp
            del ref_token_lp
            del ref_mask
            del current_lp
            del current_token_lp
            del current_mask
            del kl_mask
            del token_kl
            del masked_token_kl
            del valid_tokens
            del policy_loss
            del kl
            del candidate_loss
            del scaled_loss

            self.clear_memory()

        # ==================================================
        # OPTIMIZER STEP + UPDATE DIAGNOSTICS
        # ==================================================

        if successful_backward > 0:

            self.scaler.unscale_(
                self.optimizer
            )

            print(
                "\n" + "=" * 60
            )

            print(
                "OPTIMIZER UPDATE DIAGNOSTICS"
            )

            print(
                "=" * 60
            )

            # --------------------------------------------------
            # Snapshot trainable parameters BEFORE the update.
            #
            # Stored on CPU so this diagnostic does not consume
            # additional GPU memory.
            # --------------------------------------------------

            param_snapshot = {}

            for name, param in self.model.named_parameters():

                if param.requires_grad:

                    param_snapshot[name] = (
                        param.detach()
                        .cpu()
                        .float()
                        .clone()
                    )

            # --------------------------------------------------
            # RAW GRADIENT NORM
            #
            # clip_grad_norm_ returns the norm BEFORE clipping.
            # --------------------------------------------------

            raw_grad_norm = (
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.max_grad_norm
                )
            )

            print(
                f"Raw gradient norm: "
                f"{raw_grad_norm.item():.6f}"
            )

            # --------------------------------------------------
            # GRADIENT NORM AFTER CLIPPING
            # --------------------------------------------------

            post_clip_sq = 0.0

            for param in self.model.parameters():

                if (
                    param.requires_grad
                    and param.grad is not None
                ):

                    post_clip_sq += (
                        param.grad.detach()
                        .float()
                        .norm(2)
                        .item() ** 2
                    )

            post_clip_grad_norm = (
                post_clip_sq ** 0.5
            )

            print(
                f"Post-clip gradient norm: "
                f"{post_clip_grad_norm:.6f}"
            )

            # --------------------------------------------------
            # CHECK GRADIENT
            # --------------------------------------------------

            if not torch.isfinite(
                raw_grad_norm
            ):

                print(
                    "\nWARNING: Non-finite gradient norm."
                )

                print(
                    "Skipping optimizer step."
                )

                self.optimizer.zero_grad(
                    set_to_none=True
                )

            else:

                # --------------------------------------------------
                # ACTUAL OPTIMIZER UPDATE
                # --------------------------------------------------

                self.scaler.step(
                    self.optimizer
                )

                self.scaler.update()

                self.optimizer_steps += 1

                # --------------------------------------------------
                # MEASURE PARAMETER MOVEMENT
                # --------------------------------------------------

                parameter_change_sq = 0.0
                parameter_before_sq = 0.0

                for name, param in self.model.named_parameters():

                    if param.requires_grad:

                        before = param_snapshot[name]

                        after = (
                            param.detach()
                            .cpu()
                            .float()
                        )

                        parameter_change_sq += (
                            (after - before) ** 2
                        ).sum().item()

                        parameter_before_sq += (
                            before ** 2
                        ).sum().item()

                parameter_l2_change = (
                    parameter_change_sq ** 0.5
                )

                parameter_l2_norm = (
                    parameter_before_sq ** 0.5
                )

                relative_parameter_change = (
                    parameter_l2_change
                    / (parameter_l2_norm + 1e-12)
                )

                print(
                    f"Parameter L2 change: "
                    f"{parameter_l2_change:.10e}"
                )

                print(
                    f"Relative parameter change: "
                    f"{relative_parameter_change:.10e}"
                )

            # --------------------------------------------------
            # Free CPU snapshots
            # --------------------------------------------------

            del param_snapshot

            print(
                "=" * 60
            )

        else:

            print(
                "\nNo valid backward passes."
            )

            print(
                "Skipping optimizer step."
            )

        # ==================================================
        # METRICS
        # ==================================================

        mean_reward = (
            sum(rewards)
            / len(rewards)
        )

        average_policy_loss = (
            total_policy_loss
            / group_size
        )

        average_kl = (
            total_kl
            / group_size
        )

        average_loss = (
            total_loss
            / group_size
        )

        # ==================================================
        # LOGGING
        # ==================================================

        print(
            "\n" + "=" * 70
        )

        print(
            "GRPO UPDATE COMPLETE"
        )

        print(
            "=" * 70
        )

        print(
            f"Problem: "
            f"{problem_index}"
        )

        print(
            f"Mean reward: "
            f"{mean_reward:.4f}"
        )

        print(
            f"Min reward: "
            f"{min(rewards):.4f}"
        )

        print(
            f"Max reward: "
            f"{max(rewards):.4f}"
        )

        print(
            f"Average policy loss: "
            f"{average_policy_loss:.6f}"
        )

        print(
            f"Average KL: "
            f"{average_kl:.6f}"
        )

        print(
            f"Average GRPO loss: "
            f"{average_loss:.6f}"
        )

        # ==================================================
        # GPU MEMORY
        # ==================================================

        if self.device.type == "cuda":

            allocated = (
                torch.cuda.memory_allocated()
                / 1024**3
            )

            reserved = (
                torch.cuda.memory_reserved()
                / 1024**3
            )

            print(
                f"GPU Memory - "
                f"Allocated: "
                f"{allocated:.2f} GB | "
                f"Reserved: "
                f"{reserved:.2f} GB"
            )

        # ==================================================
        # CLEANUP
        # ==================================================

        del candidates
        del advantages
        del old_log_probs
        del reference_token_log_probs
        del reference_token_masks

        self.clear_memory()

        return {

            "problem_index":
                problem_index,

            "mean_reward":
                mean_reward,

            "policy_loss":
                average_policy_loss,

            "kl":
                average_kl,

            "loss":
                average_loss,

            "reward_details":
                reward_details

        }

    # ======================================================
    # TRAIN
    # ======================================================

    def train(self):

        print("\\n" + "=" * 70)
        print("STARTING GRPO TRAINING")
        print("=" * 70)

        if self.grpo_max_problems is None:
            max_problems = len(self.dataset)
        else:
            max_problems = min(
                int(self.grpo_max_problems),
                len(self.dataset)
            )

        if max_problems < 0:
            raise ValueError("GRPO_MAX_PROBLEMS cannot be negative.")

        if self.start_index > max_problems:
            raise RuntimeError(
                f"Checkpoint next index ({self.start_index}) is beyond the "
                f"configured GRPO limit ({max_problems}). Increase "
                "GRPO_MAX_PROBLEMS or disable resume intentionally."
            )

        print(f"Problems in configured training range: {max_problems}")
        print(f"Next dataset index: {self.start_index}")
        print(f"Already completed: {self.start_index}")
        print(f"Group size: {self.group_size}")
        print(f"Max input length: {self.max_input_length}")
        print(f"Generation max length: {self.generation_max_length}")
        print(f"Clip epsilon: {self.clip_epsilon}")
        print(f"KL coefficient: {self.kl_coefficient}")
        print("=" * 70)

        checkpoint_interval = max(
            1,
            int(getattr(TRAIN_CONFIG, "GRPO_CHECKPOINT_INTERVAL", 25))
        )

        for index in tqdm(
            range(self.start_index, max_problems),
            desc="GRPO",
            initial=self.start_index,
            total=max_problems
        ):
            sample = self.dataset[index]

            try:
                result = self.train_on_sample(sample, index + 1)

                # Persist only after the sample has completed successfully.
                self.training_results.append(result)
                completed_index = index + 1

                print(
                    f"\\nProgress: {completed_index}/{max_problems} samples "
                    f"| optimizer updates: {self.optimizer_steps}"
                )

                if completed_index % checkpoint_interval == 0:
                    self.save_training_state(completed_index)

            except torch.cuda.OutOfMemoryError:
                print("\\n" + "=" * 70)
                print("CUDA OUT OF MEMORY")
                print("=" * 70)
                self.clear_memory()
                raise

            except Exception as e:
                print(f"\\nERROR on problem {index + 1}: {e}")
                raise

        # Save a resumable state even when the final interval is incomplete.
        completed_index = max_problems
        if completed_index > 0:
            self.save_training_state(completed_index)

        # Keep the final adapter separate for inference/evaluation.
        self.save_checkpoint()

        results_path = self.save_dir / "training_results.json"
        results_temp = self.save_dir / "training_results.tmp"

        with open(results_temp, "w", encoding="utf-8") as f:
            json.dump(self.training_results, f, indent=2)

        os.replace(results_temp, results_path)

        print("\\nTraining results saved to:")
        print(results_path)
        print("\\n" + "=" * 70)
        print("GRPO TRAINING FINISHED")
        print("=" * 70)

    # ======================================================
    # SAVE CHECKPOINT
    # ======================================================

    def save_checkpoint(self):

        save_path = (
            self.save_dir
            / "final"
        )

        save_path.mkdir(
            parents=True,
            exist_ok=True
        )

        # --------------------------------------------------
        # Save the trainable GRPO adapter only.
        # --------------------------------------------------

        self.model.set_adapter(
            "default"
        )

        self.model.save_pretrained(
            save_path
        )

        # --------------------------------------------------
        # Save tokenizer
        # --------------------------------------------------

        self.tokenizer.save_pretrained(
            save_path
        )

        print(
            "\nGRPO model saved to:"
        )

        print(
            save_path
        )


    def save_training_state(self, completed_index):
        """
        Save the trainable adapter and training state.

        completed_index is the number of completed dataset samples
        and therefore the next dataset index to process.
        """

        self.save_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_name = f"checkpoint_{completed_index:06d}"
        checkpoint_path = self.save_dir / checkpoint_name
        temp_path = self.save_dir / f".{checkpoint_name}.tmp"

        # Avoid duplicate saves when the final index was just saved by
        # the periodic checkpoint interval.
        progress_path = self.save_dir / "progress.json"
        if checkpoint_path.is_dir() and progress_path.is_file():
            try:
                with open(progress_path, "r", encoding="utf-8") as f:
                    existing_progress = json.load(f)
                if (
                    existing_progress.get("latest_checkpoint") == checkpoint_name
                    and int(existing_progress.get("completed_index", -1)) == int(completed_index)
                ):
                    print(f"Checkpoint already current; skipping duplicate save: {checkpoint_path}")
                    return
            except (OSError, ValueError, TypeError):
                pass

        if checkpoint_path.exists():
            raise FileExistsError(
                f"Checkpoint already exists but is not the current published checkpoint: {checkpoint_path}"
            )

        if temp_path.exists():
            shutil.rmtree(temp_path)

        temp_path.mkdir(parents=True)

        try:
            # Save the active GRPO policy adapter.
            self.model.set_adapter("default")
            self.model.save_pretrained(temp_path)

            # Save optimizer, scaler, and training progress.
            state = {
                "completed_index": int(completed_index),
                "optimizer_steps": int(self.optimizer_steps),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scaler_state_dict": self.scaler.state_dict(),
                "results": self.training_results,
            }

            torch.save(state, temp_path / "trainer_state.pt")

            # Verify that the trainer state was written.
            if not (temp_path / "trainer_state.pt").is_file():
                raise RuntimeError("Trainer state was not saved.")

            # Publish the checkpoint only after saving has succeeded.
            temp_path.rename(checkpoint_path)

            # Update progress after publishing the checkpoint.
            progress_temp = self.save_dir / "progress.tmp"

            progress = {
                "latest_checkpoint": checkpoint_name,
                "completed_index": int(completed_index),
                "optimizer_steps": int(self.optimizer_steps),
            }

            with open(progress_temp, "w", encoding="utf-8") as f:
                json.dump(progress, f, indent=2)

            os.replace(progress_temp, progress_path)

            print(f"\nCheckpoint saved: {checkpoint_path}")
            print(f"Completed samples: {completed_index}")
            print(f"Optimizer updates: {self.optimizer_steps}")

            # Only clean up older periodic checkpoints after the new checkpoint
            # and progress.json have both been published successfully.
            # Cleanup errors should warn, not invalidate the saved checkpoint.
            try:
                self._cleanup_old_checkpoints(keep=2)
            except Exception as cleanup_error:
                print(
                    "WARNING: Checkpoint was saved, but old-checkpoint cleanup "
                    f"failed: {cleanup_error}"
                )

        except Exception:
            if temp_path.exists():
                shutil.rmtree(temp_path)
            raise


    def _cleanup_old_checkpoints(self, keep=2):
        """Keep the newest `keep` periodic checkpoints and remove older ones.

        Only directories named exactly like checkpoint_<digits> are eligible.
        The checkpoint referenced by progress.json is always protected, as are
        final model directories and backup directories.
        """
        if keep < 1:
            raise ValueError("keep must be at least 1.")

        progress_path = self.save_dir / "progress.json"
        if not progress_path.is_file():
            print("Skipping checkpoint cleanup: progress.json is missing.")
            return

        with open(progress_path, "r", encoding="utf-8") as f:
            progress = json.load(f)

        latest_name = progress.get("latest_checkpoint")
        if (
            not isinstance(latest_name, str)
            or not latest_name
            or Path(latest_name).name != latest_name
        ):
            raise RuntimeError("Invalid latest_checkpoint in progress.json; refusing cleanup.")

        checkpoints = []
        for candidate in self.save_dir.iterdir():
            if not candidate.is_dir() or not candidate.name.startswith("checkpoint_"):
                continue

            suffix = candidate.name[len("checkpoint_"):]
            if not suffix.isdigit():
                continue

            # Never treat an incomplete checkpoint as a valid retention target.
            if not (candidate / "trainer_state.pt").is_file():
                continue
            if not (candidate / "adapter_config.json").is_file():
                continue
            if not (
                (candidate / "adapter_model.safetensors").is_file()
                or (candidate / "adapter_model.bin").is_file()
            ):
                continue

            checkpoints.append((int(suffix), candidate))

        checkpoints.sort(key=lambda item: item[0], reverse=True)
        keep_names = {path.name for _, path in checkpoints[:keep]}
        keep_names.add(latest_name)

        removed = []
        for _, candidate in checkpoints:
            if candidate.name in keep_names:
                continue
            shutil.rmtree(candidate)
            removed.append(candidate.name)

        if removed:
            print("Removed older periodic checkpoints: " + ", ".join(removed))
        else:
            print(f"Checkpoint retention: keeping {len(keep_names.intersection({p.name for _, p in checkpoints}))} recent checkpoint(s).")


    def load_training_state(self):
        """
        Restore the latest checkpoint when resume is enabled.
        """

        progress_path = self.save_dir / "progress.json"

        if not getattr(TRAIN_CONFIG, "GRPO_RESUME", True):
            print("Resume disabled; starting from SFT weights.")
            return

        if not progress_path.exists():
            print("No GRPO progress file found; starting from SFT weights.")
            return

        with open(progress_path, "r", encoding="utf-8") as f:
            progress = json.load(f)

        checkpoint_name = progress.get("latest_checkpoint")

        if (
            not checkpoint_name
            or Path(checkpoint_name).name != checkpoint_name
        ):
            raise RuntimeError(
                "Invalid checkpoint name in progress.json."
            )


        checkpoint_path = self.save_dir / checkpoint_name
        state_path = checkpoint_path / "trainer_state.pt"

        if not checkpoint_path.is_dir() or not state_path.is_file():
            raise RuntimeError(
                f"Recorded checkpoint is incomplete: {checkpoint_path}"
            )
    

        state = torch.load(
            state_path,
            map_location="cpu",
            weights_only=False,
        )

        completed_index = int(state["completed_index"])

        if completed_index != int(progress["completed_index"]):
            raise RuntimeError(
                "Checkpoint and progress.json have inconsistent indices."
            )

        self.optimizer.load_state_dict(
            state["optimizer_state_dict"]
        )

        scaler_state = state.get("scaler_state_dict")

        if scaler_state:
            self.scaler.load_state_dict(scaler_state)

        if not 0 <= completed_index <= len(self.dataset):
            raise RuntimeError(
                f"Checkpoint completed_index={completed_index} is outside "
                f"the dataset range 0..{len(self.dataset)}."
            )

        saved_optimizer_steps = int(state["optimizer_steps"])
        progress_optimizer_steps = int(progress["optimizer_steps"])

        if saved_optimizer_steps != progress_optimizer_steps:
            raise RuntimeError(
                "Checkpoint and progress.json have inconsistent optimizer steps."
            )

        self.start_index = completed_index
        self.optimizer_steps = saved_optimizer_steps
        self.training_results = state.get("results", [])

        if not isinstance(self.training_results, list):
            raise RuntimeError("Checkpoint results field is not a list.")

        print("\nGRPO training state restored.")
        print(f"Checkpoint: {checkpoint_name}")
        print(f"Next dataset index: {self.start_index}")
        print(f"Optimizer updates: {self.optimizer_steps}")
        print(f"Results restored: {len(self.training_results)}")


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    trainer = GRPOTrainer()

    trainer.train()