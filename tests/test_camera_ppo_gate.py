import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'experiments'/'reward100k'))
from camera_curriculum_gate import CONTRACT, FULL_LIMIT, SCHEMA, file_digest, gate_is_open
from camera_ppo_watch import pick_cycle


class CameraGateTests(unittest.TestCase):
    def test_gate_requires_twenty_real_stops_on_the_same_model(self):
        with TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            checkpoint=tmp_path/'cycle-0005.pt'
            checkpoint.write_bytes(b'test-checkpoint')
            flights=[dict(episode_id=f'development-{i:02d}-baseline',seed=1860000+i,status='success',
                          goal_hold_steps=20,terminal_goal_distance_m=.219,terminal_horizontal_speed_m_s=.079)
                     for i in range(20)]
            gate=dict(schema=SCHEMA,contract=CONTRACT,experiment_id='a',cycle=5,complete=True,all_held=True,
                      original_layouts=20,full_limit_steps=FULL_LIMIT,checkpoint_sha256=file_digest(checkpoint),flights=flights)
            path=tmp_path/'gate.json'
            def valid(data):
                path.write_text(json.dumps(data))
                return gate_is_open(path,'a',tmp_path)
            assert valid(gate)
            for change in [dict(experiment_id='b'),dict(checkpoint_sha256='old'),dict(cycle=4),dict(full_limit_steps=64),
                           dict(contract='lidar'),dict(complete=False),dict(flights=flights[:-1]),
                           dict(flights=flights[1:]+flights[:1])]:
                assert not valid(dict(gate,**change))
            for change in [dict(goal_hold_steps=19),dict(terminal_horizontal_speed_m_s=.08),dict(status='collision'),
                           dict(terminal_goal_distance_m=.22),dict(terminal_goal_distance_m=float('nan'))]:
                assert not valid(dict(gate,flights=[dict(flights[0],**change),*flights[1:]]))

    def test_latest_checkpoint_scheduling(self):
        names=['latest.pt','cycle-0001.pt','cycle-0005.pt','cycle-0007.pt','cycle-0008.tmp']
        assert pick_cycle(names,set())==1
        assert pick_cycle(names,{1})==7
        assert pick_cycle(names,{1,7}) is None


if __name__ == "__main__":
    unittest.main()
