"""Serve the compact bundle critic with an optional execution-outcome head."""

import argparse
import sys
from pathlib import Path
from agentcomposition.paths import ROOT

sys.path[:0] = [
    str(ROOT / "services/critic"),
    str(ROOT / "training/critic/stage1"),
    str(ROOT / "training/generator"),
    str(ROOT / "models"),
]
from compact_input import serialize, compact_inventory, VERSION
from compact_context import parse_context
from serve_bundle_critic_flask import BundleCriticService, create_app


class CompactService(BundleCriticService):
    max_tools = 6

    def score_candidates(self, query, candidates, evidence_context):
        if "LLM candidates (retrieval order):" in evidence_context:
            inventory = compact_inventory(evidence_context)
        else:
            llms, tools, bundles, descriptions, strengths, _ = parse_context(evidence_context)
            inventory = {
                "llms": llms,
                "tools": tools,
                "bundles": bundles,
                "descriptions": {**descriptions, **strengths},
            }
        if any(len(candidate["tools"]) > self.max_tools for candidate in candidates):
            raise ValueError(f"At most {self.max_tools} resources can be scored per configuration")
        texts = [
            serialize(
                query, candidate, inventory, self.tokenizer, self.max_length, max_tools=self.max_tools
            )[0]
            for candidate in candidates
        ]
        return self.score_texts(texts), texts


def create_service(checkpoint_dir, easyrec_code, device, base_model=None, execution_head=None):
    if execution_head is not None:
        sys.path.insert(0, str(ROOT / "training/critic"))
        from execution_head import ExecutionCritic, load_execution_head

        head, epoch = load_execution_head(execution_head, checkpoint_dir / "best_critic.pt")
    service = CompactService(
        checkpoint_dir=str(checkpoint_dir),
        easyrec_code_dir=str(easyrec_code),
        device_name=device,
        batch_size=48,
        base_model_dir=base_model,
        verified_checkpoint=execution_head is not None,
    )
    service.metadata["serialization_version"] = VERSION
    service.max_tools = int(service.metadata.get("max_tools", service.max_tools))
    if execution_head is not None:
        service.model = ExecutionCritic(service.model, head.to(service.device)).eval()
        service.max_tools = 10
        service.metadata.update(
            execution_head=str(execution_head),
            execution_head_epoch=epoch,
            score_kind="verifier_reward_estimate",
        )
    return service


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8015)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--execution-head", type=Path)
    parser.add_argument("--base-model", type=Path)
    parser.add_argument("--easyrec-code", type=Path, default=ROOT / "models/easyrec")
    args = parser.parse_args()
    service = create_service(
        args.checkpoint_dir, args.easyrec_code, args.device, args.base_model, args.execution_head
    )
    create_app(service).run(host="127.0.0.1", port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
