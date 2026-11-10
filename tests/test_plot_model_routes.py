import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('plot_routes', Path(__file__).parents[1] / 'scripts/plot-model-routes.py')
plotter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plotter)


class PlotModelRoutesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        trace = [dict(timestamp=0, post_action_privileged_diagnostic=dict(actual_goal=[1,2,1]))]
        flights = [dict(episode_id=f'development-{i:02d}-baseline', seed=i, family=str(i), layout_id=str(i),
                        scenario='baseline', status='success', trace=trace) for i in range(20)]
        self.raw = dict(complete=True, epoch=5, checkpoint_sha256='a'*64, flights=flights,
                       evaluation_source_sha256='source', source_hashes={'recovery96_env.py':'env'})
        self.summary = dict(complete=True, valid=True, epoch=5, checkpoint_sha256='a'*64)
        self.teacher = dict(complete=True, teacher_used=True, student_autonomous=False,
            source_hashes={'recovery96_evaluation.py':'source','recovery96_env.py':'env'}, flights=[
                dict(f, teacher_used=True, student_autonomous=False, geometry={'goal':[1,2,1]}) for f in flights])

    def run_plot(self):
        for name, value in [('raw',self.raw), ('summary',self.summary), ('teacher',self.teacher)]:
            (self.root/f'{name}.json').write_text(json.dumps(value))
        args = ['plot-model-routes.py', '--evaluation', str(self.root/'raw.json'), '--summary',
                str(self.root/'summary.json'), '--teacher', str(self.root/'teacher.json'),
                '--output', str(self.root/'routes.png')]
        with patch.object(sys, 'argv', args):
            plotter.main()

    def test_scene_identity_mismatch_rejected_before_render(self):
        self.teacher['flights'][0]['seed'] = 999
        with self.assertRaisesRegex(ValueError, 'case identity'):
            self.run_plot()
        self.assertFalse((self.root/'routes.png').exists())

    def test_goal_mismatch_rejected_before_render(self):
        self.teacher['flights'][0]['geometry']['goal'] = [3,4,1]
        with self.assertRaisesRegex(ValueError, 'goal mismatch'):
            self.run_plot()

    def test_source_and_incomplete_reference_rejected(self):
        self.teacher['source_hashes']['recovery96_evaluation.py'] = 'other'
        with self.assertRaisesRegex(ValueError, 'source mismatch'):
            self.run_plot()
        self.teacher['complete'] = False
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.run_plot()


if __name__ == '__main__':
    unittest.main()
