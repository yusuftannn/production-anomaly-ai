import unittest
import base64
import json
from pathlib import Path
from unittest.mock import Mock, patch
import numpy as np
from streamlit.testing.v1 import AppTest
from core import REQUIRED

class AppTests(unittest.TestCase):
    def test_demo_training_and_inspection(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        app.button[0].click().run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.metric), 7)
        self.assertIn('Şüpheli test kaydı', [m.label for m in app.metric])
        self.assertIn('Makine bazında izleme', [header.value for header in app.subheader])
        self.assertEqual(len(app.get('plotly_chart')), 2)
        self.assertIn('Tam analiz raporunu ZIP indir', [button.label for button in app.get('download_button')])
        app.session_state['analysis'].metrics.pop('by_machine')
        app.run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertIn('Makine bazında performans', [header.value for header in app.subheader])
        machine = app.multiselect[0].options[0]
        app.multiselect[0].select(machine).run(timeout=30)
        expected = (app.session_state['analysis'].test
                .query('machine == @machine')
                .groupby('timestamp')['anomaly_score'].max().tolist())
        chart = json.loads(app.get('plotly_chart')[0].proto.spec)
        chart_y = chart['data'][0]['y']
        if isinstance(chart_y, dict):
            chart_y = np.frombuffer(base64.b64decode(chart_y['bdata']), dtype=chart_y['dtype']).tolist()
        np.testing.assert_allclose(chart_y, expected)
        app.radio(key='daily_view').set_value('Kayıt oranı').run(timeout=30)
        rate_chart = json.loads(app.get('plotly_chart')[1].proto.spec)
        chart_rates = rate_chart['data'][0]['y']
        if isinstance(chart_rates, dict):
            chart_rates = np.frombuffer(base64.b64decode(chart_rates['bdata']), dtype=chart_rates['dtype'])
        expected_rates = (app.session_state['analysis'].test.query('machine == @machine')
                          .groupby('timestamp')['predicted_anomaly'].mean())
        np.testing.assert_allclose(chart_rates, expected_rates)
        machine_rows = app.session_state['analysis'].test.query('machine == @machine')
        selected_day = machine_rows.timestamp.min().date()
        app.date_input[0].set_value((selected_day, selected_day)).run(timeout=30)
        chart = json.loads(app.get('plotly_chart')[0].proto.spec)
        chart_y = chart['data'][0]['y']
        if isinstance(chart_y, dict):
            chart_y = np.frombuffer(base64.b64decode(chart_y['bdata']), dtype=chart_y['dtype']).tolist()
        np.testing.assert_allclose(chart_y, [machine_rows[machine_rows.timestamp.dt.date == selected_day].anomaly_score.max()])
        options = app.selectbox[0].options
        self.assertEqual(len(options), len(machine_rows[machine_rows.timestamp.dt.date == selected_day]))
        self.assertTrue(all(machine in option and str(selected_day) in option for option in options))
        app.checkbox[0].uncheck().run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        app.selectbox[0].select(app.selectbox[0].options[-1]).run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any('Skor ' in item.value for item in app.markdown))

        sample = app.session_state['analysis'].test.iloc[[0]][REQUIRED]
        upload = Mock()
        upload.getvalue.return_value = sample.to_csv(index=False).encode('utf-8')
        with patch('streamlit.file_uploader', return_value=upload):
            app.run(timeout=30)
            next(button for button in app.button if button.label == 'Yeni kayıtları puanla').click().run(timeout=30)
            self.assertEqual(len(app.exception), 0)
            self.assertIn('Puanlanan kayıtları CSV indir',
                          [button.label for button in app.get('download_button')])

        app.slider[0].set_value(.75).run(timeout=30)
        self.assertEqual(len(app.metric), 0)
        self.assertEqual(len(app.exception), 0)
