from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from src.latent_agent import LatentAgent
from src.recursive_link import OuterRecursiveLink


@dataclass(frozen=True)
class CTIRolePrompts:
    prose: str = (
        "Role: CTI Prose Analyst. Extract evidence-supported named entities and relationships "
        "from the following cyber-threat-intelligence report.\n\nReport:\n"
    )
    evidence: str = (
        "Role: CTI Evidence Critic. Validate named entities and relationships against the supplied "
        "cyber-threat-intelligence evidence. Preserve only evidence-supported facts.\n\nEvidence:\n"
    )
    solver: str = (
        "Role: CTI Knowledge-Graph Solver. Produce the correct named-entity and relationship extraction "
        "from the following cyber-threat-intelligence evidence.\n\nEvidence:\n"
    )


class CTIRecursiveMAS(nn.Module):
    """Three-agent Sequential-Style RecursiveMAS for CTI extraction.

    A1 = Prose Analyst, A2 = Evidence Critic, A3 = Knowledge-Graph Solver.
    Existing LatentAgent and InnerRecursiveLink are reused; this class adds only
    three cross-agent OuterRecursiveLinks and the recursive orchestration.
    """

    def __init__(
        self,
        prose_agent: LatentAgent,
        evidence_agent: LatentAgent,
        solver_agent: LatentAgent,
        role_prompts: CTIRolePrompts | None = None,
    ):
        super().__init__()
        self.prose_agent = prose_agent
        self.evidence_agent = evidence_agent
        self.solver_agent = solver_agent
        self.role_prompts = role_prompts or CTIRolePrompts()

        self.outer_1_2 = OuterRecursiveLink(
            prose_agent.hidden_size, evidence_agent.hidden_size
        ).to(device=evidence_agent.device, dtype=torch.float32)
        self.outer_2_3 = OuterRecursiveLink(
            evidence_agent.hidden_size, solver_agent.hidden_size
        ).to(device=solver_agent.device, dtype=torch.float32)
        self.outer_3_1 = OuterRecursiveLink(
            solver_agent.hidden_size, prose_agent.hidden_size
        ).to(device=prose_agent.device, dtype=torch.float32)

    @staticmethod
    def load_inner_checkpoint(agent: LatentAgent, checkpoint_path: str | Path) -> dict:
        checkpoint = torch.load(checkpoint_path, map_location=agent.device, weights_only=False)
        if checkpoint["hidden_size"] != agent.hidden_size:
            raise ValueError(
                f"Hidden size mismatch for {checkpoint_path}: "
                f"checkpoint={checkpoint['hidden_size']}, agent={agent.hidden_size}"
            )
        agent.inner_link.load_state_dict(checkpoint["inner_link_state_dict"])
        return checkpoint

    def freeze_inner_links(self) -> None:
        for agent in (self.prose_agent, self.evidence_agent, self.solver_agent):
            agent.model.eval()
            for parameter in agent.model.parameters():
                parameter.requires_grad = False
            agent.inner_link.eval()
            for parameter in agent.inner_link.parameters():
                parameter.requires_grad = False

    def outer_parameters(self):
        yield from self.outer_1_2.parameters()
        yield from self.outer_2_3.parameters()
        yield from self.outer_3_1.parameters()

    def _prose_context(self, prose_text: str) -> str:
        return self.role_prompts.prose + prose_text.strip()

    def _evidence_context(self, evidence_text: str) -> str:
        return self.role_prompts.evidence + evidence_text.strip()

    def _solver_context(self, source_text: str) -> str:
        return self.role_prompts.solver + source_text.strip()

    def forward_latent(
        self,
        source_text: str,
        latent_steps: int,
        recursion_rounds: int,
    ) -> dict[str, torch.Tensor]:
        if latent_steps < 1:
            raise ValueError("latent_steps must be at least 1")
        if recursion_rounds < 1:
            raise ValueError("recursion_rounds must be at least 1")

        feedback_to_prose: torch.Tensor | None = None
        states: dict[str, torch.Tensor] = {}

        for _ in range(recursion_rounds):
            prose_latents = self.prose_agent.generate_latent_thoughts(
                text=self._prose_context(source_text),
                latent_steps=latent_steps,
                transferred_embeddings=feedback_to_prose,
            )
            prose_to_evidence = self.outer_1_2(prose_latents.float())

            evidence_latents = self.evidence_agent.generate_latent_thoughts(
                text=self._evidence_context(source_text),
                latent_steps=latent_steps,
                transferred_embeddings=prose_to_evidence,
            )
            evidence_to_solver = self.outer_2_3(evidence_latents.float())

            solver_latents = self.solver_agent.generate_latent_thoughts(
                text=self._solver_context(source_text),
                latent_steps=latent_steps,
                transferred_embeddings=evidence_to_solver,
            )
            feedback_to_prose = self.outer_3_1(solver_latents.float())

            states = {
                "prose_latents": prose_latents,
                "evidence_latents": evidence_latents,
                "solver_latents": solver_latents,
                "prose_to_evidence": prose_to_evidence,
                "evidence_to_solver": evidence_to_solver,
                "solver_to_prose": feedback_to_prose,
            }
        return states

    def outer_loss(
        self,
        source_text: str,
        target_text: str,
        latent_steps: int,
        recursion_rounds: int,
        max_target_tokens: int,
    ) -> torch.Tensor:
        states = self.forward_latent(source_text, latent_steps, recursion_rounds)

        target = self.solver_agent.tokenize(
            target_text,
            max_length=max_target_tokens,
            add_special_tokens=False,
        )
        target_ids = target["input_ids"]
        target_embeddings = self.solver_agent.model.get_input_embeddings()(target_ids)

        context_embeddings, context_attention = self.solver_agent.get_input_embeddings(
            self._solver_context(source_text)
        )
        latent_embeddings = self.solver_agent.inner_link(
            states["solver_latents"].float()
        ).to(self.solver_agent.model_dtype)
        latent_attention = torch.ones(
            (context_attention.shape[0], latent_embeddings.shape[1]),
            device=self.solver_agent.device,
            dtype=context_attention.dtype,
        )

        prefix_embeddings = torch.cat([context_embeddings, latent_embeddings], dim=1)
        prefix_attention = torch.cat([context_attention, latent_attention], dim=1)
        full_embeddings = torch.cat([prefix_embeddings, target_embeddings], dim=1)
        full_attention = torch.cat(
            [prefix_attention, torch.ones_like(target_ids, dtype=prefix_attention.dtype)], dim=1
        )

        outputs = self.solver_agent.model(
            inputs_embeds=full_embeddings,
            attention_mask=full_attention,
            return_dict=True,
            use_cache=False,
        )
        prefix_length = prefix_embeddings.shape[1]
        target_length = target_ids.shape[1]
        logits = outputs.logits[:, prefix_length - 1: prefix_length - 1 + target_length, :]
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1))

    def outer_state_dict(self) -> dict[str, dict[str, torch.Tensor]]:
        return {
            "outer_1_2": self.outer_1_2.state_dict(),
            "outer_2_3": self.outer_2_3.state_dict(),
            "outer_3_1": self.outer_3_1.state_dict(),
        }