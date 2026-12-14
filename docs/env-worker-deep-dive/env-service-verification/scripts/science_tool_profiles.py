"""Shared resource and import contracts for trusted Science comparisons."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ScienceToolProfile:
    """Keep hardware budgets separate from method-specific preloading."""

    pool_slots: int
    slots_per_gpu: int
    cpu_import_parent: bool
    shared_bert: bool = False
    author_placement: str = "first_fit"
    binding: str = "default"

    def resolve_binding(self, selected):
        if self.binding != "default" and selected not in ("default", self.binding):
            raise ValueError("The selected profile already sets Env container binding.")
        return self.binding if selected == "default" else selected

    def settings(self, name, *, bert=False, local_tf=False, env_binding="default"):
        if env_binding not in ("default", "late", "first_ready"):
            raise ValueError("Unknown Env container binding.")
        if bert and not self.cpu_import_parent:
            raise ValueError("BERT preloading requires the shared CPU import parent.")
        if local_tf and not self.cpu_import_parent:
            raise ValueError("Local Transformers needs the CPU parent.")
        env_binding = self.resolve_binding(env_binding)
        placement = "first_fit"
        if self.cpu_import_parent:
            if name == "env_full":
                placement = "least_pressure"
            elif name not in ("episode_static", "command_static"):
                placement = self.author_placement
        return {
            "pool_slots": self.pool_slots,
            "env_binding": env_binding if name == "env_full" else "default",
            "local_tf": local_tf and name == "env_full",
            "slots_per_gpu": self.slots_per_gpu,
            "cpu_import_parent": self.cpu_import_parent,
            "base_language_import": self.cpu_import_parent,
            "bert_mode": "eager" if self.shared_bert or (bert and name == "env_full") else "off",
            "command_placement_policy": placement,
        }


PROFILES = {
    "classic": ScienceToolProfile(8, 1, False),
    "capacity16": ScienceToolProfile(16, 0, True, author_placement="fixed_rotation"),
    "ready16": ScienceToolProfile(16, 0, True, shared_bert=True, binding="first_ready"),
}


def add_tool_arguments(parser):
    parser.add_argument(
        "--late-bind-containers",
        action="store_true",
        help="Limit pending container assignments to available startup slots across the comparison.",
    )
    parser.add_argument(
        "--env-local-transformers",
        action="store_true",
        help="Stage verified Transformers sources on local disk for the full Env arm.",
    )
    parser.add_argument(
        "--env-binding", choices=("default", "late", "first_ready"), default="default",
        help="Full Env arm only. Use late binding or let the pool own in-flight container starts.",
    )
    parser.add_argument("--tool-profile", choices=tuple(PROFILES), default="classic")
    parser.add_argument(
        "--env-preload-bert",
        action="store_true",
        help="Import BERT classes in the trusted CPU parent of the full Env arm only.",
    )
