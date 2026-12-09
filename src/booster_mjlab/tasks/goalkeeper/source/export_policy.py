"""Export a source HIMPPO goalkeeper checkpoint as one deployable actor.

Input: [1, 750] = 10 frames x 75 (oldest first). Output: [1, 22] raw action
(joint target = default_pos + 0.25 * action, K1_JOINT_ORDER).

    uv run --no-sync python -m booster_mjlab.tasks.goalkeeper.source.export_policy \
        --checkpoint logs/rsl_rl/k1_goalkeeper_source/<run>/model_12000.pt --out deploy/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from .vendor.actor_critic import ActorCritic


class DeployActor(nn.Module):
    def __init__(self, ac: ActorCritic):
        super().__init__()
        self.history_encoder = ac.history_encoder
        self.ball_estimator = ac.ball_estimator
        self.region_estimator = ac.region_estimator
        self.actor = ac.actor
        self.n = ac.num_one_step_obs

    def forward(self, obs_history: torch.Tensor) -> torch.Tensor:
        latent = self.history_encoder(obs_history)
        ball = self.ball_estimator(obs_history)
        region = torch.argmax(self.region_estimator(obs_history), dim=-1, keepdim=True)
        x = torch.cat((obs_history[:, -self.n :], latent, ball, region.float()), dim=-1)
        return self.actor(x)


def load_actor_critic(path: str) -> ActorCritic:
    p = torch.load(path, map_location="cpu", weights_only=True)
    actor = p["config"]["actor"]
    ac = ActorCritic(
        750,
        92,
        75,
        10,
        22,
        actor_hidden_dims=actor["hidden_dims"],
        critic_hidden_dims=p["config"]["critic"]["hidden_dims"],
        activation=actor["activation"],
    )
    ac.load_state_dict(p["actor_critic"])
    return ac.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="deploy")
    ap.add_argument("--name", default="k1_goalkeeper")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    ac = load_actor_critic(a.checkpoint)
    model = DeployActor(ac).eval()
    x = torch.randn(256, 750)
    with torch.no_grad():
        ref = ac.act_inference(x)
        assert torch.allclose(model(x), ref, atol=1e-6)

    ts = torch.jit.script(model)
    ts.save(str(out / f"{a.name}.pt"))
    with torch.no_grad():
        err = (torch.jit.load(str(out / f"{a.name}.pt"))(x) - ref).abs().max()
    print(f"torchscript max abs err {err:.2e}")

    torch.onnx.export(
        model,
        torch.zeros(1, 750),
        str(out / f"{a.name}.onnx"),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=17,
        dynamo=False,
    )
    try:
        import onnxruntime as ort

        s = ort.InferenceSession(str(out / f"{a.name}.onnx"))
        y = torch.cat([torch.from_numpy(s.run(None, {"obs": x[i : i + 1].numpy()})[0])
                       for i in range(len(x))])
        print(f"onnx max abs err {(y - ref).abs().max():.2e}")
    except ImportError:
        print("onnxruntime not installed; onnx not verified")


if __name__ == "__main__":
    main()
