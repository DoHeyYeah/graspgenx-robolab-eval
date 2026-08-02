from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from planning_policy.actions import AbsoluteIKWaypoint
from planning_policy.base import ControlPolicy
from planning_policy.classification import TaskClassification, TaskClassificationIndex
from planning_policy.collector import CollectionConfig, SuccessfulTrajectoryCollector
from planning_policy.plans import HumanAttemptPlan, PnPAttemptPlan, PnPPrimitive
from planning_policy.pnp import PnPPolicy
from planning_policy.pnp_long_terms import PnPLongTermsPolicy
from planning_policy.types import PolicyContext, PolicyStep


IDENTITY = (1.0, 0.0, 0.0, 0.0)


def waypoint(phase: str) -> AbsoluteIKWaypoint:
    return AbsoluteIKWaypoint(
        position=(0.1, 0.2, 0.3),
        quaternion_wxyz=IDENTITY,
        gripper_closed=False,
        steps=1,
        phase=phase,
    )


class FakeProvider:
    def __init__(self, primitives: int = 1):
        self.primitives = primitives

    def pnp_plan(self, context, *, env=None, env_cfg=None):
        del context, env, env_cfg
        return PnPAttemptPlan(
            primitives=tuple(
                PnPPrimitive(name=f"primitive_{index}", waypoints=(waypoint(f"p{index}"),))
                for index in range(self.primitives)
            ),
            metadata={},
        )

    def human_plan(self, context, *, env=None, env_cfg=None):
        del context, env, env_cfg
        return HumanAttemptPlan(
            actions=np.zeros((2, 8), dtype=np.float32),
            phase_labels=(),
            metadata={"action_frame": "base_link"},
        )


class FixedPolicy(ControlPolicy):
    category = "PnP"

    def reset(self, context, *, env=None, env_cfg=None):
        del context, env, env_cfg

    def act(self, observation):
        del observation
        return PolicyStep(np.zeros(8, dtype=np.float32), "hold")


class FakeRecorder:
    def __init__(self):
        self.cfg = SimpleNamespace(
            dataset_export_mode="DatasetExportMode.EXPORT_SUCCEEDED_ONLY"
        )
        self.current_index = None
        self.saved = []
        self.filename = None
        self.flush_interval = None

    def set_flush_interval(self, interval):
        self.flush_interval = interval

    def set_hdf5_file(self, filename):
        self.filename = filename

    def set_episode_index(self, index, env_ids=None):
        del env_ids
        self.current_index = index

    def export_episodes(self, env_ids=None):
        del env_ids
        if self.current_index is not None:
            self.saved.append(self.current_index)
            self.current_index = None

    def clear(self, env_ids=None):
        del env_ids
        self.current_index = None


class FakeEnv:
    num_envs = 1
    max_episode_length = 3
    device = "cpu"
    action_space = SimpleNamespace(shape=(8,))

    def __init__(self):
        self.recorder_manager = FakeRecorder()
        self.all_terminated = False
        self._result = {"env_id": 0, "success": None, "step": None}
        self._seed = 0
        self._step = 0

    def reset_eval_state(self):
        self.all_terminated = False
        self._result = {"env_id": 0, "success": None, "step": None}

    def reset(self, seed=None):
        self._seed = int(seed)
        self._step = 0
        return {}, {}

    def step(self, action):
        assert np.asarray(action).shape == (1, 8)
        self._step += 1
        if self._step == 2:
            success = self._seed % 2 == 1
            self.all_terminated = True
            self._result = {"env_id": 0, "success": success, "step": self._step}
            if success:
                self.recorder_manager.export_episodes([0])
        return {}, None, None, None, {}

    def get_env_results(self):
        return [self._result]


class PlanningPolicyTests(unittest.TestCase):
    def test_classification_covers_all_tasks(self):
        index = TaskClassificationIndex.load()
        self.assertEqual(len(index.tasks()), 120)
        self.assertEqual(index.category_for("BananaInBowlTask"), "PnP")
        self.assertEqual(index.category_for("ReorientJugTask"), "human_skill")

    def test_waypoint_identity_offset_action(self):
        action = waypoint("test").to_action(IDENTITY)
        np.testing.assert_allclose(action[:3], (0.1, 0.2, 0.3))
        np.testing.assert_allclose(action[3:7], IDENTITY)
        self.assertEqual(float(action[7]), 0.0)

    def test_single_pnp_rejects_multiple_primitives(self):
        policy = PnPPolicy(FakeProvider(primitives=2), eef_offset_wxyz=IDENTITY)
        context = PolicyContext("Task", "PnP", 0, 0)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            policy.reset(context)

    def test_long_policy_preserves_primitive_order(self):
        policy = PnPLongTermsPolicy(
            FakeProvider(primitives=2), eef_offset_wxyz=IDENTITY
        )
        context = PolicyContext("Task", "PnP_long_terms", 0, 0)
        policy.reset(context)
        first = policy.act({})
        second = policy.act({})
        held = policy.act({})
        self.assertEqual((first.primitive_index, first.phase), (0, "p0"))
        self.assertEqual((second.primitive_index, second.phase), (1, "p1"))
        self.assertTrue(held.program_exhausted)

    def test_collector_discards_failure_and_saves_success(self):
        env = FakeEnv()
        task = TaskClassification("Task", "PnP", "do it", "scene.usda", "task.py")
        with tempfile.TemporaryDirectory() as directory:
            collector = SuccessfulTrajectoryCollector(
                env=env,
                env_cfg=SimpleNamespace(instruction="do it"),
                policy=FixedPolicy(),
                task=task,
                output_dir=Path(directory),
                config=CollectionConfig(num_successes=1, max_attempts=3, seed_base=0),
                action_adapter=lambda action, _: action[None, :],
            )
            summary = collector.collect()
            self.assertTrue(summary.complete)
            self.assertEqual(summary.collected_successes, 1)
            self.assertEqual(summary.attempts_used, 2)
            self.assertEqual(env.recorder_manager.saved, [0])
            self.assertEqual(env.recorder_manager.flush_interval, 0)
            payload = json.loads(
                (Path(directory) / "collection_manifest.json").read_text()
            )
            self.assertEqual(payload["collected_successes"], 1)
            self.assertFalse(payload["attempts"][0]["success"])
            self.assertTrue(payload["attempts"][1]["success"])


if __name__ == "__main__":
    unittest.main()
