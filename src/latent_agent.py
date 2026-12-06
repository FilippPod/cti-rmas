import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.recursive_link import InnerRecursiveLink


class LatentAgent(nn.Module):
    def __init__(
        self,
        model_id: str,
        device: str,
        model_dtype: torch.dtype,
    ):
        super().__init__()

        self.device = device
        self.model_dtype = model_dtype

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=model_dtype,
        ).to(device)

        self.model.eval()
        self.model.config.use_cache = False

        for parameter in self.model.parameters():
            parameter.requires_grad = False

        self.hidden_size = self.model.config.hidden_size

        self.inner_link = InnerRecursiveLink(
            self.hidden_size
        ).to(
            device=device,
            dtype=torch.float32,
        )

    def tokenize(
        self,
        text: str,
        max_length: int = 256,
        add_special_tokens: bool = True,
    ) -> dict[str, torch.Tensor]:
        return self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            add_special_tokens=add_special_tokens,
        ).to(self.device)

    def get_input_embeddings(
        self,
        text: str,
        max_length: int = 256,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = self.tokenize(text, max_length=max_length)

        embeddings = self.model.get_input_embeddings()(
            inputs["input_ids"]
        )

        return embeddings, inputs["attention_mask"]

    def rollout(
        self,
        context_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
        latent_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
        - hidden latent thoughts H: [batch, latent_steps, hidden_size]
        - R_in(H): [batch, latent_steps, hidden_size]

        R_in(H) is simultaneously concatenated to inputs_embeds
        as the input for the next step of latent generation.
        """

        running_embeddings = context_embeddings
        running_attention_mask = attention_mask

        latent_thoughts = []
        predicted_input_embeddings = []

        for _ in range(latent_steps):
            outputs = self.model(
                inputs_embeds=running_embeddings,
                attention_mask=running_attention_mask,
                output_hidden_states=True,
                return_dict=True,
                use_cache=False,
            )

            hidden_state = outputs.hidden_states[-1][:, -1, :].float()

            predicted_embedding = self.inner_link(hidden_state)

            latent_thoughts.append(hidden_state)
            predicted_input_embeddings.append(predicted_embedding)

            running_embeddings = torch.cat(
                [
                    running_embeddings,
                    predicted_embedding.to(self.model_dtype).unsqueeze(1),
                ],
                dim=1,
            )

            next_attention = torch.ones(
                (running_attention_mask.shape[0], 1),
                device=self.device,
                dtype=running_attention_mask.dtype,
            )

            running_attention_mask = torch.cat(
                [running_attention_mask, next_attention],
                dim=1,
            )

        return (
            torch.stack(latent_thoughts, dim=1),
            torch.stack(predicted_input_embeddings, dim=1),
        )

    def generate_latent_thoughts(
        self,
        text: str,
        latent_steps: int,
        transferred_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        `transferred_embeddings` are output as an `OuterRecursiveLink` from the previous agent.
        They are appended to the agent's own context.
        """

        context_embeddings, attention_mask = self.get_input_embeddings(text)

        if transferred_embeddings is not None:
            transferred_embeddings = transferred_embeddings.to(
                device=self.device,
                dtype=self.model_dtype,
            )

            transfer_attention = torch.ones(
                (
                    attention_mask.shape[0],
                    transferred_embeddings.shape[1],
                ),
                device=self.device,
                dtype=attention_mask.dtype,
            )

            context_embeddings = torch.cat(
                [context_embeddings, transferred_embeddings],
                dim=1,
            )

            attention_mask = torch.cat(
                [attention_mask, transfer_attention],
                dim=1,
            )

        latent_thoughts, _ = self.rollout(
            context_embeddings=context_embeddings,
            attention_mask=attention_mask,
            latent_steps=latent_steps,
        )

        return latent_thoughts

    def inner_loss(
        self,
        source_text: str,
        target_text: str,
        max_target_tokens: int = 8,
    ) -> torch.Tensor:
        """
        L_in = 1 - cosine_similarity(R_in(H), Emb(y))

        source_text = x, e.g., a fragment of a CTI report
        target_text = y, e.g., the reference extraction JSON
        """

        target = self.tokenize(
            target_text,
            max_length=max_target_tokens,
            add_special_tokens=False,
        )

        target_embeddings = self.model.get_input_embeddings()(
            target["input_ids"]
        ).detach().float()

        latent_steps = target_embeddings.shape[1]

        source_embeddings, source_attention_mask = self.get_input_embeddings(
            source_text
        )

        _, predicted_embeddings = self.rollout(
            context_embeddings=source_embeddings,
            attention_mask=source_attention_mask,
            latent_steps=latent_steps,
        )

        cosine_similarity = F.cosine_similarity(
            predicted_embeddings,
            target_embeddings,
            dim=-1,
        )

        return 1 - cosine_similarity.mean()